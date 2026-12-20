"""Meta-learnable Graphormer-RT with an adaptable condition context ``z``.

Substrate for the metadata-conditioned MAML method (``doc/METHOD.md``). Structurally
identical to ``timp.models.grt_wrapper.GraphormerRTWrapper`` — same
``chrom_enc`` (ChromEncoder) + ``graphormer`` (GraphormerRT) submodules — so a
meta-pretrained ``state_dict`` drops straight into the live GRT for target adaptation fine-tuning.

The one behavioural difference: the chromatography embedding ``z`` (GRT's ``chrom_emb``
global node) is an **adaptable per-task context** rather than something recomputed per
molecule. ``task_context`` produces the initial ``z0 = ChromEncoder(metadata)`` for a task;
the meta inner loop adapts ``z`` on the support set; ``predict`` runs the graphormer with a
supplied ``z`` shared across the task's molecules (all of which share one condition).

Not eagerly imported by ``timp.models.__init__`` — it pulls in RDKit (via ``graphormer_features``)
and pandas (via ``chrom_encoder``). Import the submodule directly.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

from .chrom_encoder import ChromEncoder
from .graphormer_rt import GraphormerRT
from .graphormer_features import MAX_SPD

# key under which per-molecule device tensors are memoised on each graph dict
_DEV_CACHE_KEY = "_grt_dev_cache"

# param-name prefix of GRT's final MLP head — the inner-loop-adapted "decoder"
HEAD_PREFIX = "graphormer.mlp."


class Graphormer(nn.Module):
    """GraphormerRT + ChromEncoder wired for MAML with an adaptable condition context.

    Submodule names (``chrom_enc``, ``graphormer``) match the baseline wrapper so
    ``load_state_dict`` is interchangeable in both directions.
    """

    def __init__(
        self,
        emb_dim: int = 512,
        n_heads: int = 64,
        n_layers: int = 8,
        n_mlp_layers: int = 4,
        attn_dropout: float = 0.15,
        dropout: float = 0.05,
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.chrom_enc = ChromEncoder(out_dim=emb_dim)
        self.graphormer = GraphormerRT(
            emb_dim=emb_dim,
            n_heads=n_heads,
            n_layers=n_layers,
            n_mlp_layers=n_mlp_layers,
            attn_dropout=attn_dropout,
            dropout=dropout,
        )

    # --- condition context z ---------------------------------------------------
    def task_context(
        self, chrom_int_row: torch.Tensor, chrom_float_row: torch.Tensor
    ) -> torch.Tensor:
        """``z0 = ChromEncoder(metadata)`` for ONE task, shape ``(emb_dim,)``.

        The rows are a task's (constant) chromatography features; any row works since
        they are identical across all molecules in a dataset. Differentiable w.r.t. the
        ChromEncoder weights, so ``z0`` is meta-learned in the outer loop.
        """
        ci = chrom_int_row.reshape(1, -1)
        cf = chrom_float_row.reshape(1, -1)
        return self.chrom_enc(ci, cf).squeeze(0)

    # --- per-molecule device tensors, memoised on the graph dict ----------------
    @staticmethod
    def _dev_tensors(gd: dict, device: torch.device):
        """Get-or-build the molecule's device tensors (atom feats, degrees, and the full
        ``spd`` matrix incl. CLS/chrom rows), cached ON the (fold-persistent) graph dict so
        the host->device build happens once, not on every meta forward. Returns
        ``(atom, in_deg, out_deg, spd_full, n_atoms)``."""
        c = gd.get(_DEV_CACHE_KEY)
        if c is not None and c[0].device == device:
            return c
        n = int(gd["n_atoms"])
        atom = torch.as_tensor(gd["atom_feats"], dtype=torch.float32, device=device)
        in_deg = torch.as_tensor(gd["in_degrees"], dtype=torch.long, device=device)
        out_deg = torch.as_tensor(gd["out_degrees"], dtype=torch.long, device=device)
        SEQ = n + 2
        sf = torch.full((SEQ, SEQ), MAX_SPD, dtype=torch.long, device=device)
        if n > 0:
            sf[2:, 2:] = torch.as_tensor(gd["spd_matrix"], device=device).clamp(0, MAX_SPD - 1).long()
        sf[0, :] = 0; sf[:, 0] = 0                 # CLS row/col
        sf[1, 2:] = 1; sf[2:, 1] = 1               # chrom <-> atoms = 1
        sf[1, 0] = 0; sf[0, 1] = 0; sf[1, 1] = 0   # chrom <-> CLS = 0
        sf.fill_diagonal_(0)
        c = (atom, in_deg, out_deg, sf, n)
        gd[_DEV_CACHE_KEY] = c
        return c

    # --- forward with a supplied (possibly adapted) z --------------------------
    def predict(
        self,
        graphs: List[Optional[dict]],
        z: torch.Tensor,
        device: Optional[torch.device] = None,
    ) -> torch.Tensor:
        """Run the graphormer over a batch of molecular graphs with a shared condition
        context ``z`` (``(emb_dim,)``). Returns ``(B,)`` predictions in normalized-RT space.

        The whole set is processed in ONE padded batched forward (``GraphormerRT.forward_batch``)
        rather than a per-molecule Python loop — ~9x fewer GPU launches, numerically identical
        (padded keys are ``-inf``-masked; only the CLS token is read). ``z`` is passed straight in
        as ``chrom_emb`` (bypassing the per-molecule ChromEncoder call in the baseline wrapper),
        which is what lets the meta inner loop adapt it."""
        device = device if device is not None else z.device
        B = len(graphs)
        valid = [(i, g) for i, g in enumerate(graphs) if g is not None]
        if not valid:
            return torch.zeros(B, device=device)

        mats = [self._dev_tensors(g, device) for _, g in valid]
        V = len(valid)
        Nmax = max(m[4] for m in mats)
        SEQ = Nmax + 2
        F = int(mats[0][0].shape[1])
        atom = torch.zeros(V, Nmax, F, device=device)
        in_deg = torch.zeros(V, Nmax, dtype=torch.long, device=device)
        out_deg = torch.zeros(V, Nmax, dtype=torch.long, device=device)
        spd = torch.zeros(V, SEQ, SEQ, dtype=torch.long, device=device)
        pad = torch.ones(V, SEQ, dtype=torch.bool, device=device)   # True = padded
        for b, (a, di, do, sf, n) in enumerate(mats):
            if n > 0:
                atom[b, :n] = a
                in_deg[b, :n] = di
                out_deg[b, :n] = do
            spd[b, :n + 2, :n + 2] = sf
            pad[b, :n + 2] = False                                  # CLS, chrom, real atoms valid

        preds_v = self.graphormer.forward_batch(atom, spd, in_deg, out_deg, z, pad)  # (V,)
        if V == B:
            return preds_v
        out = torch.zeros(B, device=device)
        slots = torch.tensor([i for i, _ in valid], dtype=torch.long, device=device)
        return out.index_add(0, slots, preds_v)

    # ``forward`` == ``predict`` so ``torch.func.functional_call(model, head_overrides,
    # (graphs, z))`` can drive the model with a functionally-adapted head in the meta loop.
    def forward(self, graphs, z, device=None):
        return self.predict(graphs, z, device=device)

    # --- inner-loop adapted head ----------------------------------------------
    def head_param_names(self) -> List[str]:
        """Parameter names adapted in the meta inner loop alongside ``z`` (ANIL-style):
        GRT's final MLP head. The encoder (atom/edge/degree/spatial embeddings + graphormer
        layers) stays shared, meta-learned in the outer loop only."""
        return [n for n, _ in self.named_parameters() if n.startswith(HEAD_PREFIX)]

    def encoder_param_names(self) -> List[str]:
        """Molecular encoder (frozen at target adaptation / molecular alignment axis): graphormer layers,
        excluding the head (``mlp``) and the condition projection (``chrom_proj``)."""
        return [n for n, _ in self.named_parameters()
                if n.startswith("graphormer.") and not n.startswith(HEAD_PREFIX)
                and not n.startswith("graphormer.chrom_proj.")]

    def condition_param_names(self) -> List[str]:
        """Condition pathway (condition alignment axis): ChromEncoder + chrom projection."""
        return [n for n, _ in self.named_parameters()
                if n.startswith("chrom_enc.") or n.startswith("graphormer.chrom_proj.")]
