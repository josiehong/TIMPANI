"""Graphormer-RT architecture (Ying et al., NeurIPS 2021; Stienstra et al. Anal. Chem. 2025).

The metadata-conditioned molecular Graphormer adapted for retention-time prediction:
  - Atom projection + centrality encoding (in/out-degree bias)
  - Spatial encoding (shortest-path-distance bias, per head)
  - Global chromatography node (connected to all atoms)
  - Multi-head attention with the biases injected, mCLS readout, MLP decoder -> RT

Featurization lives in ``graphormer_features.py``; the meta-learnable wrapper is ``graphormer.py``
(class ``Graphormer``); the Stienstra baseline wrapper is ``grt_wrapper.py``.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .graphormer_features import ATOM_FEAT_DIM, BOND_FEAT_DIM, MAX_DEGREE, MAX_SPD


# ---------------------------------------------------------------------------
# Graphormer layer
# ---------------------------------------------------------------------------

class GraphormerMultiHeadAttention(nn.Module):
    """
    Multi-head self-attention with additive biases for Graphormer:
      - centrality bias (per-node, from degree)
      - spatial bias (per pair, from SPD)
      - edge bias (per pair, average of edge features along path)
    """

    def __init__(self, emb_dim: int, n_heads: int, attn_dropout: float = 0.15):
        super().__init__()
        assert emb_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = emb_dim // n_heads
        self.scale = math.sqrt(self.head_dim)

        self.qkv = nn.Linear(emb_dim, 3 * emb_dim)
        self.proj = nn.Linear(emb_dim, emb_dim)
        self.attn_drop = nn.Dropout(attn_dropout)

    def forward(
        self,
        x: torch.Tensor,            # (B, N, D)
        spatial_bias: torch.Tensor, # (B, N, N, H)  — per-head spatial bias
        mask: Optional[torch.Tensor] = None,  # (B, N) padding mask
    ) -> torch.Tensor:
        B, N, D = x.shape
        H = self.n_heads
        d = self.head_dim

        qkv = self.qkv(x).reshape(B, N, 3, H, d).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]   # each (B, H, N, d)

        attn = torch.matmul(q, k.transpose(-2, -1)) / self.scale  # (B, H, N, N)

        # add spatial bias: (B, N, N, H) → (B, H, N, N)
        attn = attn + spatial_bias.permute(0, 3, 1, 2)

        if mask is not None:
            # mask: (B, N) True=padded
            attn = attn.masked_fill(mask[:, None, None, :], float("-inf"))

        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        out = torch.matmul(attn, v)          # (B, H, N, d)
        out = out.transpose(1, 2).reshape(B, N, D)
        return self.proj(out)


class GraphormerLayer(nn.Module):
    def __init__(self, emb_dim: int, n_heads: int, attn_dropout: float = 0.15, dropout: float = 0.05):
        super().__init__()
        self.attn = GraphormerMultiHeadAttention(emb_dim, n_heads, attn_dropout)
        self.ffn = nn.Sequential(
            nn.Linear(emb_dim, 4 * emb_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * emb_dim, emb_dim),
            nn.Dropout(dropout),
        )
        self.norm1 = nn.LayerNorm(emb_dim)
        self.norm2 = nn.LayerNorm(emb_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, spatial_bias, mask=None):
        x = x + self.drop(self.attn(self.norm1(x), spatial_bias, mask))
        x = x + self.drop(self.ffn(self.norm2(x)))
        return x


# ---------------------------------------------------------------------------
# Full Graphormer-RT model
# ---------------------------------------------------------------------------

class GraphormerRT(nn.Module):
    """
    Graphormer-RT: molecular Graphormer with global chromatography node.

    Input per molecule:
      - atom_feats: (n_atoms, ATOM_FEAT_DIM)
      - edge_index: (2, n_edges)
      - edge_feats: (n_edges, BOND_FEAT_DIM)
      - spd_matrix: (n_atoms, n_atoms) — shortest-path distances
      - chrom_emb: (emb_dim,) — output of ChromEncoder for this dataset

    Architecture:
      1. Atom projection: Linear(ATOM_FEAT_DIM, emb_dim)
      2. Prepend mCLS token (learned)
      3. Insert chrom node after mCLS (receives chrom_emb via linear projection)
         → chrom node is at position 1; mCLS at position 0; atoms at 2..N+1
      4. Centrality encoding: learnable bias per in-degree / out-degree
      5. Spatial encoding: learnable scalar per SPD value (per head)
      6. Edge encoding: average bond feats along path → per-pair bias
      7. 8 × GraphormerLayer
      8. Read mCLS token → 4-layer MLP → RT
    """

    CHROM_NODE_IDX = 1   # position of global chromatography node in sequence
    CLS_NODE_IDX = 0     # position of mCLS token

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
        self.n_heads = n_heads

        # Atom embedding
        self.atom_proj = nn.Linear(ATOM_FEAT_DIM, emb_dim)

        # mCLS token (learnable)
        self.cls_token = nn.Parameter(torch.zeros(emb_dim))

        # Chrom node projection (chrom_emb already at emb_dim from ChromEncoder)
        self.chrom_proj = nn.Linear(emb_dim, emb_dim)

        # Centrality encoding: separate for in/out degree
        self.in_degree_enc = nn.Embedding(MAX_DEGREE + 2, emb_dim, padding_idx=0)
        self.out_degree_enc = nn.Embedding(MAX_DEGREE + 2, emb_dim, padding_idx=0)

        # Spatial encoding: scalar per head per SPD value
        self.spatial_enc = nn.Embedding(MAX_SPD + 2, n_heads, padding_idx=0)

        # Edge encoding: project bond features → scalar per head
        self.edge_proj = nn.Linear(BOND_FEAT_DIM, n_heads)

        # Graphormer encoder layers
        self.layers = nn.ModuleList([
            GraphormerLayer(emb_dim, n_heads, attn_dropout, dropout)
            for _ in range(n_layers)
        ])

        # Final MLP after mCLS
        mlp_layers = []
        in_dim = emb_dim
        for k in range(n_mlp_layers - 1):
            mlp_layers += [nn.Linear(in_dim, emb_dim), nn.GELU(), nn.Dropout(dropout)]
            in_dim = emb_dim
        mlp_layers += [nn.Linear(in_dim, 1)]
        self.mlp = nn.Sequential(*mlp_layers)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)
                if m.padding_idx is not None:
                    nn.init.zeros_(m.weight[m.padding_idx])

    def forward(
        self,
        atom_feats: torch.Tensor,    # (N, ATOM_FEAT_DIM)
        edge_index: torch.Tensor,    # (2, E)
        edge_feats: torch.Tensor,    # (E, BOND_FEAT_DIM)
        spd_matrix: torch.Tensor,    # (N, N)  int
        in_degrees: torch.Tensor,    # (N,)    int
        out_degrees: torch.Tensor,   # (N,)    int
        chrom_emb: torch.Tensor,     # (emb_dim,)
    ) -> torch.Tensor:
        """Process a single molecule. Returns scalar RT prediction."""
        N = atom_feats.shape[0]
        device = atom_feats.device

        # 1. Atom projections + centrality
        x_atoms = self.atom_proj(atom_feats)  # (N, D)
        deg_in = (in_degrees.clamp(0, MAX_DEGREE)).long()
        deg_out = (out_degrees.clamp(0, MAX_DEGREE)).long()
        x_atoms = x_atoms + self.in_degree_enc(deg_in) + self.out_degree_enc(deg_out)

        # 2. Build sequence: [CLS, CHROM, atom_0, ..., atom_{N-1}]
        cls = self.cls_token.unsqueeze(0)                          # (1, D)
        chrom = self.chrom_proj(chrom_emb).unsqueeze(0)            # (1, D)
        x = torch.cat([cls, chrom, x_atoms], dim=0)               # (N+2, D)
        SEQ = N + 2

        # 3. Build spatial bias (SEQ, SEQ, n_heads)
        #    - Atom-atom: from spd_matrix
        #    - CLS ↔ anything: spd=0 (treated as same node)
        #    - Chrom ↔ atom: spd=1 (virtual edge, distinct value)
        #    - Chrom ↔ CLS: spd=0
        spd_full = torch.full((SEQ, SEQ), MAX_SPD, dtype=torch.long, device=device)
        # atom-atom block (offset by 2)
        spd_full[2:, 2:] = spd_matrix.clamp(0, MAX_SPD - 1).long()
        # CLS row/col
        spd_full[self.CLS_NODE_IDX, :] = 0
        spd_full[:, self.CLS_NODE_IDX] = 0
        # Chrom row/col: distance 1 to all atoms, 0 to CLS
        spd_full[self.CHROM_NODE_IDX, 2:] = 1
        spd_full[2:, self.CHROM_NODE_IDX] = 1
        spd_full[self.CHROM_NODE_IDX, self.CLS_NODE_IDX] = 0
        spd_full[self.CLS_NODE_IDX, self.CHROM_NODE_IDX] = 0
        spd_full[self.CHROM_NODE_IDX, self.CHROM_NODE_IDX] = 0
        # diagonal
        spd_full.fill_diagonal_(0)

        spatial_bias = self.spatial_enc(spd_full)  # (SEQ, SEQ, n_heads)
        # add batch dim
        spatial_bias = spatial_bias.unsqueeze(0)   # (1, SEQ, SEQ, n_heads)

        x = x.unsqueeze(0)  # (1, SEQ, D)

        # 4. Encoder layers
        for layer in self.layers:
            x = layer(x, spatial_bias, mask=None)

        # 5. Read CLS token and decode
        cls_out = x[0, self.CLS_NODE_IDX]  # (D,)
        return self.mlp(cls_out).squeeze(-1)  # scalar

    def forward_batch(
        self,
        atom_feats: torch.Tensor,   # (B, Nmax, ATOM_FEAT_DIM)  padded, zeros in pad rows
        spd_full: torch.Tensor,     # (B, SEQ, SEQ) long   SEQ = Nmax + 2, CLS/chrom rows filled
        in_degrees: torch.Tensor,   # (B, Nmax) long        pad rows = 0 (-> padding_idx)
        out_degrees: torch.Tensor,  # (B, Nmax) long
        chrom_emb: torch.Tensor,    # (emb_dim,)            shared condition context z
        pad_mask: torch.Tensor,     # (B, SEQ) bool         True = padded / invalid position
    ) -> torch.Tensor:              # (B,)
        """Batched equivalent of ``forward`` over a padded set of molecules that share one
        condition ``chrom_emb`` (the meta support/query set). Numerically identical to running
        ``forward`` per molecule: padded key positions are ``-inf``-masked in attention and only
        the CLS token (position 0) is read out, so padding never leaks. Edge encoding is omitted
        to match ``forward`` (which also does not apply ``edge_proj``)."""
        B, Nmax, _ = atom_feats.shape
        # 1. atom projection + centrality (padding_idx=0 -> zero bias on pad rows)
        x_atoms = self.atom_proj(atom_feats)
        x_atoms = x_atoms + self.in_degree_enc(in_degrees.clamp(0, MAX_DEGREE)) \
                          + self.out_degree_enc(out_degrees.clamp(0, MAX_DEGREE))
        # 2. prepend [CLS, CHROM] per item
        cls = self.cls_token.view(1, 1, -1).expand(B, 1, -1)
        chrom = self.chrom_proj(chrom_emb).view(1, 1, -1).expand(B, 1, -1)
        x = torch.cat([cls, chrom, x_atoms], dim=1)          # (B, SEQ, D)
        # 3. spatial bias + encoder layers (attention masks padded keys)
        spatial_bias = self.spatial_enc(spd_full)            # (B, SEQ, SEQ, H)
        for layer in self.layers:
            x = layer(x, spatial_bias, mask=pad_mask)
        # 4. read CLS + decode
        return self.mlp(x[:, self.CLS_NODE_IDX]).squeeze(-1)  # (B,)
