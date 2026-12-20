"""TimpTrainer: target-anchored, gradient-aligned ANIL meta-training (TIMPANI stage 1).

Target-task adaptation is implemented in ``timp.timp_integration``.

Each episode adapts the head, and for metadata-aware backbones the condition context
``z`` (initialized as ``z0 = model.task_context(metadata)``), on a support set; the outer loop
updates all parameters on the query set. First-order by default: the inner update is computed on
detached tensors and added back as a constant offset, so the query gradient reaches the encoder,
the head base and ``z0`` without differentiating through the inner loop.

Model contract (``timp.models.gnn.GNN``, ``timp.models.graphormer.Graphormer``):
``forward(graphs, z)``, ``task_context(int_row, float_row)``, ``emb_dim``, and
``head_param_names()``, ``encoder_param_names()``, ``condition_param_names()``. A metadata-free
backbone (GIN) gets ``z0=None``: the inner loop adapts the head only and ``z`` stays zero.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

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
            "inner_lr": 1e-3,          # 1e-2 is unstable from a cold start
            "meta_lr": 1e-4,
            "num_inner_steps": 5,
            "meta_weight_decay": 0.01,
            "second_order": False,
            "inner_grad_clip": 1.0,
            "grad_clip": 1.0,
            "align": "none",           # none | mol | cond | both
            "align_alpha": 0.5,        # both, sum: alpha * mol + (1 - alpha) * cond
            "align_combine": "sum",    # both: sum | prod
            "align_ema": 0.9,          # EMA of the target reference gradient
        }
        self.config = {**default, **(config or {})}
        self.device = device
        self.model = model.to(device)
        self.criterion = nn.HuberLoss(delta=1.0)
        self.meta_optimizer = AdamW(self.model.parameters(), lr=self.config["meta_lr"],
                                    weight_decay=self.config["meta_weight_decay"])
        self._head_names = self.model.head_param_names()
        # Alignment groups: molecular = encoder, condition = metadata encoder (empty for GIN).
        self._enc_names = list(self.model.encoder_param_names())
        self._chrom_names = list(self.model.condition_param_names())
        self._align_names = self._enc_names + self._chrom_names
        self._g_tgt = None             # EMA of the target reference gradient {name: tensor}

    @staticmethod
    def _clip_grads(grads, max_norm):
        """Scale grads to a max total L2 norm; None if any is non-finite."""
        total = torch.sqrt(sum((g.detach() ** 2).sum() for g in grads))
        if not torch.isfinite(total):
            return None
        scale = torch.clamp(max_norm / (total + 1e-6), max=1.0)
        return [g * scale for g in grads]

    def _adapt(self, support_graphs: List[dict], support_labels: torch.Tensor,
               z0: Optional[torch.Tensor]) -> Tuple[Optional[torch.Tensor], Dict[str, torch.Tensor], float]:
        """Inner loop: adapt the head (and z unless z0 is None) on the support set.
        Returns (z or None, head params, last support loss)."""
        params = dict(self.model.named_parameters())
        head = {n: params[n].detach().clone().requires_grad_(True) for n in self._head_names}
        adapt_z = z0 is not None
        z = z0.detach().clone().requires_grad_(True) if adapt_z \
            else torch.zeros(self.model.emb_dim, device=self.device)
        lr = self.config["inner_lr"]
        final_loss = float("nan")
        for _ in range(self.config["num_inner_steps"]):
            loss = self.criterion(functional_call(self.model, head, (support_graphs, z)), support_labels)
            if not torch.isfinite(loss):
                break                  # blow-up: stop adapting rather than propagate NaN
            wrt = ([z] if adapt_z else []) + [head[n] for n in self._head_names]
            grads = torch.autograd.grad(loss, wrt, create_graph=self.config["second_order"])
            grads = self._clip_grads(grads, self.config["inner_grad_clip"])
            if grads is None:
                break
            if adapt_z:
                z, grads = z - lr * grads[0], grads[1:]
            head = {n: head[n] - lr * g for n, g in zip(self._head_names, grads)}
            final_loss = loss.item()
        return (z if adapt_z else None), head, final_loss

    def _meta_backward(self, support_graphs, support_labels, query_graphs, query_labels,
                       chrom_int_row, chrom_float_row):
        """One episode: adapt, then backprop the query loss into ``.grad`` (no optimizer step).
        Returns (query_loss, support_loss, ok); on a non-finite loss or grad, ok=False and the
        grads are zeroed."""
        self.model.train()
        support_labels = support_labels.to(self.device)
        query_labels = query_labels.to(self.device)
        z0 = None
        if chrom_int_row is not None:
            z0 = self.model.task_context(chrom_int_row.to(self.device), chrom_float_row.to(self.device))
        z_adapt, head_adapt, sup_loss = self._adapt(support_graphs, support_labels, z0)

        params = dict(self.model.named_parameters())
        zero = torch.zeros(self.model.emb_dim, device=self.device)
        if self.config["second_order"]:
            z_outer = z_adapt if z_adapt is not None else zero
            head = head_adapt
        else:                          # first order: inner update as a constant offset
            z_outer = z0 + (z_adapt - z0.detach()) if z_adapt is not None else zero
            head = {n: params[n] + (head_adapt[n] - params[n].detach()) for n in self._head_names}
        q_loss = self.criterion(functional_call(self.model, head, (query_graphs, z_outer)), query_labels)

        self.meta_optimizer.zero_grad()
        if not torch.isfinite(q_loss):
            return float("nan"), sup_loss, False
        q_loss.backward()
        if not all(p.grad is None or torch.isfinite(p.grad).all() for p in self.model.parameters()):
            self.meta_optimizer.zero_grad()
            return float("nan"), sup_loss, False
        return q_loss.item(), sup_loss, True

    @staticmethod
    def _group_cos(grads, ref, names):
        """Cosine between the current grads and the reference over one parameter group."""
        names = [n for n in names if grads.get(n) is not None and n in ref]
        if not names:
            return float("nan")
        g = torch.cat([grads[n].flatten() for n in names])
        r = torch.cat([ref[n].flatten() for n in names])
        denom = g.norm() * r.norm()
        if denom < 1e-12:
            return float("nan")
        return (torch.dot(g, r) / denom).item()

    def _alignments(self):
        """(a_mol, a_cond): cosines of the current ``.grad`` with the target reference."""
        params = dict(self.model.named_parameters())
        grads = {n: params[n].grad for n in self._align_names}
        a_mol = a_cond = float("nan")
        if self._g_tgt is not None:
            if self.config["align"] in ("mol", "both"):
                a_mol = self._group_cos(grads, self._g_tgt, self._enc_names)
            if self.config["align"] in ("cond", "both"):
                a_cond = self._group_cos(grads, self._g_tgt, self._chrom_names)
        return a_mol, a_cond

    def _combine(self, a_mol, a_cond):
        """Alignments -> source weight via (1 + cos) / 2: anti-aligned 0, orthogonal 0.5,
        aligned 1; a NaN axis counts as 0.5."""
        def soft(a):
            return (1.0 + a) / 2.0 if a == a else 0.5
        sm, sc = soft(a_mol), soft(a_cond)
        if self.config["align"] == "mol":
            return sm
        if self.config["align"] == "cond":
            return sc
        if self.config["align_combine"] == "prod":
            return sm * sc
        a = self.config["align_alpha"]
        return a * sm + (1.0 - a) * sc

    def _ema_ref_from_grad(self):
        """EMA-update the target reference gradient from the current ``.grad``."""
        params = dict(self.model.named_parameters())
        ema = self.config["align_ema"]
        if self._g_tgt is None:
            self._g_tgt = {}
        for n in self._align_names:
            if params[n].grad is None:
                continue
            g = params[n].grad.detach().clone()
            if n in self._g_tgt:
                self._g_tgt[n].mul_(ema).add_(g, alpha=1.0 - ema)
            else:
                self._g_tgt[n] = g

    def _step(self, accum=None):
        """Optionally install accumulated grads, then clip and take one optimizer step."""
        if accum is not None:
            for n, p in self.model.named_parameters():
                p.grad = accum[n]
        nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=self.config["grad_clip"])
        self.meta_optimizer.step()

    def _zeros(self):
        return {n: torch.zeros_like(p) for n, p in self.model.named_parameters()}

    def _add_grads(self, accum, w=1.0):
        for n, p in self.model.named_parameters():
            if p.grad is not None:
                accum[n].add_(p.grad.detach(), alpha=w)

    def meta_step(self, support_graphs, support_labels, query_graphs, query_labels,
                  chrom_int_row=None, chrom_float_row=None):
        """One source episode, scaled by its alignment weight w once a target reference exists
        (w = 1 otherwise). Returns (query_loss, support_loss, a_mol, a_cond, w)."""
        q, sup_loss, ok = self._meta_backward(support_graphs, support_labels, query_graphs,
                                              query_labels, chrom_int_row, chrom_float_row)
        a_mol = a_cond = float("nan")
        w = 1.0
        if not ok:
            return q, sup_loss, a_mol, a_cond, w
        if self.config["align"] != "none" and self._g_tgt is not None:
            a_mol, a_cond = self._alignments()
            w = self._combine(a_mol, a_cond)
            for p in self.model.parameters():
                if p.grad is not None:
                    p.grad.mul_(w)
        self._step()
        return q, sup_loss, a_mol, a_cond, w

    def meta_batch_step(self, target_ep, source_eps):
        """Target-anchored step: accumulate 1 * g_target + sum_i w_i * g_source_i and take ONE
        optimizer step, so the relative weights survive Adam's normalization. The target episode
        also refreshes the alignment reference. Episodes are (sup_g, sup_lab, qry_g, qry_lab, ci, cf).
        Returns (q_target, mean_q_source, mean_w, mean_a_mol, mean_a_cond, per-source weights)."""
        accum = self._zeros()
        q_t, _, ok = self._meta_backward(*target_ep)
        if ok:
            self._add_grads(accum)
            self._ema_ref_from_grad()
        self.meta_optimizer.zero_grad()

        qs, ws, ams, acs, ws_per = [], [], [], [], []
        for ep in source_eps:
            q, _, ok = self._meta_backward(*ep)
            if not ok:
                ws_per.append(float("nan"))
                continue
            a_mol, a_cond = self._alignments()
            w = self._combine(a_mol, a_cond)
            self._add_grads(accum, w)
            qs.append(q); ws.append(w); ws_per.append(float(w)); ams.append(a_mol); acs.append(a_cond)
            self.meta_optimizer.zero_grad()

        self._step(accum)
        self.meta_optimizer.zero_grad()
        m = lambda xs: float(np.nanmean(xs)) if xs and any(x == x for x in xs) else float("nan")
        return q_t, m(qs), m(ws), m(ams), m(acs), ws_per

    def meta_step_pool_support(self, source_supports, target_query):
        """``--meta_mode pool_support``: adapt the head on each source's support set, take the
        outer gradient on the target's query, and step once over the batch (metadata-free)."""
        tqg, tql = target_query
        accum = self._zeros()
        qs = []
        for sg, sl in source_supports:
            q, _, ok = self._meta_backward(sg, sl, tqg, tql, None, None)
            if ok:
                self._add_grads(accum)
                qs.append(q)
            self.meta_optimizer.zero_grad()
        self._step(accum)
        self.meta_optimizer.zero_grad()
        return float(np.nanmean(qs)) if qs else float("nan")
