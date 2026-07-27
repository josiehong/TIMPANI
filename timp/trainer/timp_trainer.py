"""TimpTrainer — target-anchored ANIL meta-training for TIMPANI (backbone-agnostic).

Stage 1 of ``doc/METHOD.md``. Meta-learns a Graphormer-RT init over a pool of RepoRT tasks
by adapting, in the inner loop, an **adaptable condition context ``z``** (the chrom node,
init ``z0 = ChromEncoder(metadata)``) together with the model **head** on each task's support
set; the outer loop updates the shared encoder + head-base + ``ChromEncoder`` on the query set.

Adapted set (locked config): ``z`` + head (GRT's final MLP) — ANIL-style, so the shared
encoder is not adapted on the tiny support (it is adapted later, in Stage-2 fine-tuning).

First-order MAML by default (``second_order=False``): the inner adaptation is computed on
detached tensors, then reapplied as a constant offset to the meta parameters in a
differentiable outer forward, so the query gradient reaches the encoder, the head base, and
``ChromEncoder`` (via ``z0``) without differentiating through the inner update.

Model contract (see ``timp.models.graphormer.Graphormer``):
  * ``task_context(chrom_int_row, chrom_float_row) -> z0``   (``None`` for a metadata-free run)
  * ``forward(graphs, z) -> preds``                          (== ``predict``)
  * ``head_param_names() -> [str]``

Metadata-free ablation (the "GIN" arm): pass ``z0=None``; the inner loop then adapts the head
only and the forward uses a zero condition (head-only MAML). The exact metadata-free backbone
is wired in the driver, not here.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW

try:
    from torch.func import functional_call
except ImportError:  # pragma: no cover - older PyTorch
    from torch.nn.utils.stateless import functional_call


class TimpTrainer:
    def __init__(self, model, device, config: Optional[dict] = None):
        default = {
            "inner_lr": 1e-3,          # cold-start (no warmup) is unstable at 1e-2
            "meta_lr": 1e-4,
            "num_inner_steps": 5,
            "meta_weight_decay": 0.01,
            "second_order": False,
            "inner_grad_clip": 1.0,    # clip inner-loop grads (prevents cold-start blow-up)
            "grad_clip": 1.0,          # clip outer meta-grads
            # --- target-specific gradient-alignment weighting (Stage-1) ---
            "align": "none",           # none | mol | cond | both
            "align_alpha": 0.5,        # both: w = alpha*relu(a_mol) + (1-alpha)*relu(a_cond)
            "align_combine": "sum",    # both: sum | prod
            "align_ema": 0.9,          # EMA on the target reference gradient
        }
        self.config = {**default, **(config or {})}
        self.device = device
        self.model = model.to(device)
        self.criterion = nn.HuberLoss(delta=1.0)   # Huber (delta=1): matches the paper's training loss
        self.meta_optimizer = AdamW(
            self.model.parameters(),
            lr=self.config["meta_lr"],
            weight_decay=self.config["meta_weight_decay"],
        )
        self._head_names = self.model.head_param_names()

        # Alignment param groups (backbone-agnostic): molecular = encoder; condition = ChromEncoder
        # + projection (empty for metadata-free backbones). Sourced from the model's contract when
        # available; falls back to GRT prefixes otherwise. The head is excluded (per-task readout).
        names = [n for n, _ in self.model.named_parameters()]
        if hasattr(self.model, "encoder_param_names"):
            self._enc_names = list(self.model.encoder_param_names())
            self._chrom_names = list(self.model.condition_param_names()) \
                if hasattr(self.model, "condition_param_names") else []
        else:
            self._enc_names = [n for n in names if n.startswith("graphormer.")
                               and not n.startswith("graphormer.mlp.")
                               and not n.startswith("graphormer.chrom_proj.")]
            self._chrom_names = [n for n in names
                                 if n.startswith("chrom_enc.") or n.startswith("graphormer.chrom_proj.")]
        self._align_names = self._enc_names + self._chrom_names
        self._g_tgt = None            # EMA of the target reference gradient: {name: tensor}

    @staticmethod
    def _clip_grads(grads, max_norm):
        """Scale a list of grads to a max total L2 norm; return None if any is non-finite."""
        total = torch.sqrt(sum((g.detach() ** 2).sum() for g in grads))
        if not torch.isfinite(total):
            return None
        scale = torch.clamp(max_norm / (total + 1e-6), max=1.0)
        return [g * scale for g in grads]

    # --- inner loop (detached; first-order) ------------------------------------
    def _adapt(
        self,
        support_graphs: List[dict],
        support_labels: torch.Tensor,
        z0: Optional[torch.Tensor],
    ) -> Tuple[Optional[torch.Tensor], Dict[str, torch.Tensor], float]:
        """Adapt ``z`` + head on the support set. Returns the adapted (z, head-dict) and the
        final support loss. With ``second_order=False`` everything here is detached from the
        meta parameters (grads are computed with ``create_graph=False``)."""
        second_order = self.config["second_order"]
        params = dict(self.model.named_parameters())
        # head starts from the meta values; z starts from z0 (both as inner leaves)
        head = {n: params[n].detach().clone().requires_grad_(True) for n in self._head_names}
        if z0 is None:
            z = torch.zeros(self.model.emb_dim, device=self.device)  # metadata-free: fixed zero context
            adapt_z = False
        else:
            z = z0.detach().clone().requires_grad_(True)
            adapt_z = True

        inner_lr = self.config["inner_lr"]
        clip = self.config["inner_grad_clip"]
        final_loss = float("nan")
        for _ in range(self.config["num_inner_steps"]):
            preds = functional_call(self.model, head, (support_graphs, z))
            loss = self.criterion(preds, support_labels)
            if not torch.isfinite(loss):
                break  # cold-start blow-up — stop adapting instead of propagating NaN
            wrt = ([z] if adapt_z else []) + [head[n] for n in self._head_names]
            grads = torch.autograd.grad(loss, wrt, create_graph=second_order)
            grads = self._clip_grads(grads, clip)
            if grads is None:
                break  # non-finite grads
            i = 0
            if adapt_z:
                z = z - inner_lr * grads[0]
                i = 1
            head = {n: head[n] - inner_lr * g for n, g in zip(self._head_names, grads[i:])}
            final_loss = loss.item()
        return (z if adapt_z else None), head, final_loss

    # --- adapt + outer forward + backward (no optimizer step) ------------------
    def _meta_backward(self, support_graphs, support_labels, query_graphs, query_labels,
                       chrom_int_row, chrom_float_row):
        """One episode's forward/backward. Zeroes then populates ``.grad`` on the meta params.
        Returns (query_loss, support_loss, ok) — ok=False (grad zeroed) if the loss/grad is
        non-finite, so callers skip the update instead of corrupting the meta params."""
        self.model.train()
        support_labels = support_labels.to(self.device)
        query_labels = query_labels.to(self.device)

        z0 = None
        if chrom_int_row is not None:
            z0 = self.model.task_context(chrom_int_row.to(self.device), chrom_float_row.to(self.device))

        z_adapt, head_adapt, sup_loss = self._adapt(support_graphs, support_labels, z0)

        params = dict(self.model.named_parameters())
        if self.config["second_order"]:
            z_outer = z_adapt if z_adapt is not None else torch.zeros(self.model.emb_dim, device=self.device)
            head_over = head_adapt
        else:
            # first-order: reapply the detached inner delta as a constant offset onto the meta
            # params, so grad reaches z0->ChromEncoder and the head base (encoder grad flows
            # through the untouched params inside functional_call).
            z_outer = (z0 + (z_adapt - z0.detach())) if z_adapt is not None \
                else torch.zeros(self.model.emb_dim, device=self.device)
            head_over = {n: params[n] + (head_adapt[n] - params[n].detach()) for n in self._head_names}

        preds = functional_call(self.model, head_over, (query_graphs, z_outer))
        q_loss = self.criterion(preds, query_labels)

        self.meta_optimizer.zero_grad()
        if not torch.isfinite(q_loss):
            return float("nan"), sup_loss, False
        q_loss.backward()
        finite = all(p.grad is None or torch.isfinite(p.grad).all() for p in self.model.parameters())
        if not finite:
            self.meta_optimizer.zero_grad()
            return float("nan"), sup_loss, False
        return q_loss.item(), sup_loss, True

    # --- target reference gradient (per-fold; leakage-safe) --------------------
    def update_target_ref(self, support_graphs, support_labels, query_graphs, query_labels,
                          chrom_int_row, chrom_float_row):
        """EMA-refresh the target reference gradient ``self._g_tgt`` from the target's TRAIN fold.
        Does NOT step the optimizer (only reads .grad)."""
        _, _, ok = self._meta_backward(support_graphs, support_labels, query_graphs, query_labels,
                                       chrom_int_row, chrom_float_row)
        if ok:
            params = dict(self.model.named_parameters())
            ema = self.config["align_ema"]
            if self._g_tgt is None:
                self._g_tgt = {}
            for n in self._align_names:
                g = params[n].grad
                if g is None:
                    continue
                g = g.detach().clone()
                if n in self._g_tgt:
                    self._g_tgt[n].mul_(ema).add_(g, alpha=1.0 - ema)
                else:
                    self._g_tgt[n] = g
        self.meta_optimizer.zero_grad()

    @staticmethod
    def _group_cos(grads, ref, names):
        """Cosine between the current grads and the reference over one parameter group."""
        gs = [grads[n].flatten() for n in names if grads.get(n) is not None and n in ref]
        rs = [ref[n].flatten() for n in names if grads.get(n) is not None and n in ref]
        if not gs:
            return float("nan")
        g = torch.cat(gs); r = torch.cat(rs)
        denom = g.norm() * r.norm()
        if denom < 1e-12:
            return float("nan")
        return (torch.dot(g, r) / denom).item()

    def _combine(self, a_mol, a_cond):
        """Alignments -> a task weight via the soft mapping ``(1+cos)/2``: anti-aligned (cos=-1)
        -> 0, orthogonal (cos=0) -> 0.5, aligned (cos=1) -> 1. Much less collapse-prone than
        ``relu(cos)`` when high-dim gradient cosines cluster near 0. nan axis -> 0.5 (neutral)."""
        def soft(a):
            return (1.0 + a) / 2.0 if a == a else 0.5
        sm, sc = soft(a_mol), soft(a_cond)
        mode = self.config["align"]
        if mode == "mol":
            return sm
        if mode == "cond":
            return sc
        if self.config["align_combine"] == "prod":
            return sm * sc
        a = self.config["align_alpha"]
        return a * sm + (1.0 - a) * sc

    # --- one meta-training step ------------------------------------------------
    def meta_step(self, support_graphs, support_labels, query_graphs, query_labels,
                  chrom_int_row=None, chrom_float_row=None):
        """Run one source-task episode. Returns (query_loss, support_loss, a_mol, a_cond, w).
        When ``align != none`` and a target reference exists, the source's meta-update is scaled
        by ``w`` (gradient alignment with the target); otherwise ``w=1``."""
        q, sup_loss, ok = self._meta_backward(support_graphs, support_labels, query_graphs,
                                              query_labels, chrom_int_row, chrom_float_row)
        a_mol = a_cond = float("nan")
        w = 1.0
        if not ok:
            return q, sup_loss, a_mol, a_cond, w

        if self.config["align"] != "none" and self._g_tgt is not None:
            params = dict(self.model.named_parameters())
            grads = {n: params[n].grad for n in self._align_names}
            if self.config["align"] in ("mol", "both"):
                a_mol = self._group_cos(grads, self._g_tgt, self._enc_names)
            if self.config["align"] in ("cond", "both"):
                a_cond = self._group_cos(grads, self._g_tgt, self._chrom_names)
            w = self._combine(a_mol, a_cond)
            for p in self.model.parameters():
                if p.grad is not None:
                    p.grad.mul_(w)

        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config["grad_clip"])
        self.meta_optimizer.step()
        return q, sup_loss, a_mol, a_cond, w

    # --- target-anchored weighted meta-batch (accumulate, then one step) -------
    def _ema_ref_from_grad(self):
        """EMA-update the target reference gradient from the params' current ``.grad``."""
        params = dict(self.model.named_parameters())
        ema = self.config["align_ema"]
        if self._g_tgt is None:
            self._g_tgt = {}
        for n in self._align_names:
            g = params[n].grad
            if g is None:
                continue
            g = g.detach().clone()
            if n in self._g_tgt:
                self._g_tgt[n].mul_(ema).add_(g, alpha=1.0 - ema)
            else:
                self._g_tgt[n] = g

    def _alignments(self):
        """Per-axis cosines of the current ``.grad`` vs the target reference. Returns (a_mol, a_cond)."""
        params = dict(self.model.named_parameters())
        grads = {n: params[n].grad for n in self._align_names}
        a_mol = a_cond = float("nan")
        if self._g_tgt is not None:
            if self.config["align"] in ("mol", "both"):
                a_mol = self._group_cos(grads, self._g_tgt, self._enc_names)
            if self.config["align"] in ("cond", "both"):
                a_cond = self._group_cos(grads, self._g_tgt, self._chrom_names)
        return a_mol, a_cond

    def meta_batch_step(self, target_ep, source_eps):
        """One target-anchored step: accumulate ``1·g_target + Σ_i w_i·g_source_i`` and take a
        SINGLE optimizer step (so the relative weights survive Adam's normalization). The target
        both (a) contributes with weight 1 and (b) refreshes the alignment reference. Each episode
        is ``(sup_g, sup_lab, qry_g, qry_lab, ci, cf)``.
        Returns (q_target, mean_q_source, mean_w, mean_a_mol, mean_a_cond, ws_per)."""
        accum = {n: torch.zeros_like(p) for n, p in self.model.named_parameters()}

        # 1. target: weight 1 + refresh the alignment reference
        q_t, _, ok = self._meta_backward(*target_ep)
        if ok:
            for n, p in self.model.named_parameters():
                if p.grad is not None:
                    accum[n].add_(p.grad.detach())
            self._ema_ref_from_grad()
        self.meta_optimizer.zero_grad()

        # 2. sources: weight by gradient alignment with the target reference
        qs, ws, ams, acs = [], [], [], []
        ws_per = []                                                    # per-source weight aligned to source_eps (NaN if skipped)
        for ep in source_eps:
            q, _, ok = self._meta_backward(*ep)
            if not ok:
                ws_per.append(float("nan"))
                continue
            a_mol, a_cond = self._alignments()
            w = self._combine(a_mol, a_cond)
            for n, p in self.model.named_parameters():
                if p.grad is not None:
                    accum[n].add_(p.grad.detach(), alpha=w)
            qs.append(q); ws.append(w); ws_per.append(float(w))
            ams.append(a_mol); acs.append(a_cond)
            self.meta_optimizer.zero_grad()

        # 3. one Adam step on the accumulated, weighted gradient
        for n, p in self.model.named_parameters():
            p.grad = accum[n]
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config["grad_clip"])
        self.meta_optimizer.step()
        self.meta_optimizer.zero_grad()

        m = lambda xs: float(np.nanmean(xs)) if xs and any(x == x for x in xs) else float("nan")
        return q_t, m(qs), m(ws), m(ams), m(acs), ws_per

    def meta_step_pool_support(self, source_supports, target_query):
        """Variant meta-step (``--meta_mode pool_support``): inner-adapt the head on each SOURCE
        support set, then take the outer (meta) gradient on the TARGET's query. Sources are the
        support; the target's own data is the query. Accumulates over the source batch and takes a
        single optimizer step. Metadata-free path (``z=None``); intended for the GIN backbone."""
        tqg, tql = target_query
        accum = {n: torch.zeros_like(p) for n, p in self.model.named_parameters()}
        qs = []
        for sg, sl in source_supports:
            q, _, ok = self._meta_backward(sg, sl, tqg, tql, None, None)  # adapt on source, query on target
            if not ok:
                self.meta_optimizer.zero_grad()
                continue
            for n, p in self.model.named_parameters():
                if p.grad is not None:
                    accum[n].add_(p.grad.detach())
            qs.append(q)
            self.meta_optimizer.zero_grad()
        for n, p in self.model.named_parameters():
            p.grad = accum[n]
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config["grad_clip"])
        self.meta_optimizer.step()
        self.meta_optimizer.zero_grad()
        return float(np.nanmean(qs)) if qs else float("nan")

    # --- convenience meta-training loop ----------------------------------------
    def meta_train(self, episodes: Sequence[dict], max_steps: int, verbose: bool = False) -> List[float]:
        """Iterate task episodes (dicts with support/query graphs+labels and chrom rows),
        cycling if needed, for ``max_steps`` meta-steps. Returns the query-loss trace."""
        trace = []
        n = len(episodes)
        for step in range(max_steps):
            ep = episodes[step % n]
            q, s, *_ = self.meta_step(
                ep["support_graphs"], ep["support_labels"],
                ep["query_graphs"], ep["query_labels"],
                ep.get("chrom_int_row"), ep.get("chrom_float_row"),
            )
            trace.append(q)
            if verbose and (step + 1) % max(1, max_steps // 10) == 0:
                print(f"[meta {step+1}/{max_steps}] query={q:.4f} support={s:.4f}", flush=True)
        return trace

    def save(self, path: str):
        torch.save(self.model.state_dict(), path)
