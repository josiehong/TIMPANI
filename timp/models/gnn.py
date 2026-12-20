"""Pure-PyTorch metadata-free GNN backbone for TIMPANI (no DGL / no PyG).

``GNN`` implements the same meta contract as ``Graphormer`` — ``task_context`` (returns
``None``: metadata-free), ``forward(graphs, z)`` == ``predict``, ``head_param_names``,
``encoder_param_names`` — so it drops straight into ``TimpTrainer`` (ANIL: inner loop adapts the head
only; encoder meta-learned in the outer loop). Message passing is done with ``index_add`` /
``scatter_reduce`` over an ``edge_index``, so the whole method runs anywhere torch runs.

Currently a GIN encoder; MPNN/GAT slot in behind the same ``GNN`` interface. Graphs are the dicts
from ``timp.models.gnn_features.smiles_to_gnn_graph`` ({node_attr, edge_attr, edge_index, n_node}).

GIN: Xu et al., How Powerful are Graph Neural Networks?, ICLR 2019."""

from __future__ import annotations

import copy
import time
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn

_READOUT = {"mean": "mean", "sum": "sum", "max": "amax"}


class GINLayer(nn.Module):
    """h_v <- act(LayerNorm(MLP((1+eps)h_v + sum_{u in N(v)} h_u))).
    LayerNorm (not BatchNorm): no running stats -> meta/functional-safe, and empirically the
    best/most stable norm on the small per-task RT datasets."""

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.eps = nn.Parameter(torch.zeros(1))
        self.norm = nn.LayerNorm(dim)
        self.act = nn.ReLU()
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            agg = torch.zeros_like(h).index_add(0, dst, h[src])
        else:
            agg = torch.zeros_like(h)
        out = self.mlp((1.0 + self.eps) * h + agg)
        return self.drop(self.act(self.norm(out)))


class GINEncoder(nn.Module):
    def __init__(self, node_in_feats: int, emb_dim: int, num_layers: int, dropout: float):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(node_in_feats, emb_dim), nn.ReLU())
        self.layers = nn.ModuleList([GINLayer(emb_dim, dropout) for _ in range(num_layers)])

    def forward(self, x, edge_index, edge_attr=None):
        h = self.project(x)
        for layer in self.layers:
            h = layer(h, edge_index)
        return h


class MPNNLayer(nn.Module):
    """Edge-conditioned message passing (Gilmer et al.): m_v = sum_{u->v} MLP([h_u, h_v, e_uv]);
    h_v <- GRUCell(m_v, h_v)."""

    def __init__(self, dim: int, edge_in: int, dropout: float = 0.1):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(2 * dim + edge_in, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.gru = nn.GRUCell(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, edge_index, edge_attr):
        if edge_index.numel() > 0:
            src, dst = edge_index[0], edge_index[1]
            m = self.msg(torch.cat([h[src], h[dst], edge_attr], dim=1))
            agg = torch.zeros_like(h).index_add(0, dst, m)
        else:
            agg = torch.zeros_like(h)
        return self.drop(self.norm(self.gru(agg, h)))


class MPNNEncoder(nn.Module):
    def __init__(self, node_in_feats, edge_in_feats, emb_dim, num_layers, dropout):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(node_in_feats, emb_dim), nn.ReLU())
        self.layers = nn.ModuleList([MPNNLayer(emb_dim, edge_in_feats, dropout) for _ in range(num_layers)])

    def forward(self, x, edge_index, edge_attr=None):
        h = self.project(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        return h


class GATLayer(nn.Module):
    """Multi-head graph attention (Velickovic et al.) with self-loops; pure-torch segment softmax."""

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert dim % heads == 0, "emb_dim must be divisible by heads"
        self.heads, self.dk = heads, dim // heads
        self.W = nn.Linear(dim, dim, bias=False)
        self.a_src = nn.Parameter(torch.empty(heads, self.dk))
        self.a_dst = nn.Parameter(torch.empty(heads, self.dk))
        nn.init.xavier_uniform_(self.a_src); nn.init.xavier_uniform_(self.a_dst)
        self.leaky = nn.LeakyReLU(0.2)
        self.norm = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, edge_index, edge_attr=None):
        N = h.size(0)
        Wh = self.W(h).view(N, self.heads, self.dk)
        loop = torch.arange(N, device=h.device)
        if edge_index.numel() > 0:
            src = torch.cat([edge_index[0], loop]); dst = torch.cat([edge_index[1], loop])
        else:
            src, dst = loop, loop
        e = self.leaky((Wh[src] * self.a_src).sum(-1) + (Wh[dst] * self.a_dst).sum(-1))   # (E, H)
        # stable segment softmax over incoming edges per dst, per head
        idxH = dst.unsqueeze(1).expand(-1, self.heads)
        mx = h.new_full((N, self.heads), float("-inf")).scatter_reduce(0, idxH, e, reduce="amax", include_self=False)
        a = (e - mx[dst]).exp()
        denom = h.new_zeros(N, self.heads).index_add(0, dst, a) + 1e-16
        alpha = self.drop(a / denom[dst])                                                 # (E, H)
        out = h.new_zeros(N, self.heads, self.dk).index_add(0, dst, alpha.unsqueeze(-1) * Wh[src])
        return self.norm(out.reshape(N, self.heads * self.dk))


class GATEncoder(nn.Module):
    def __init__(self, node_in_feats, emb_dim, num_layers, heads, dropout):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(node_in_feats, emb_dim), nn.ReLU())
        self.layers = nn.ModuleList([GATLayer(emb_dim, heads, dropout) for _ in range(num_layers)])
        self.act = nn.ELU()

    def forward(self, x, edge_index, edge_attr=None):
        h = self.project(x)
        for layer in self.layers:
            h = self.act(layer(h, edge_index, edge_attr))
        return h


class GNN(nn.Module):
    """Metadata-free GNN predictor wired for MAML/ANIL. ``z`` is accepted but ignored."""

    HEAD_PREFIX = "head."

    def __init__(
        self,
        node_in_feats: int,
        edge_in_feats: int = 8,
        emb_dim: int = 300,
        num_layers: int = 5,
        n_mlp_layers: int = 2,
        dropout: float = 0.1,
        readout: str = "mean",
        predictor_hidden: int = 256,
        heads: int = 4,
        backbone: str = "gin",
    ):
        super().__init__()
        self.emb_dim = emb_dim
        self.readout_mode = _READOUT[readout]
        if backbone == "gin":
            self.encoder = GINEncoder(node_in_feats, emb_dim, num_layers, dropout)
        elif backbone == "mpnn":
            self.encoder = MPNNEncoder(node_in_feats, edge_in_feats, emb_dim, num_layers, dropout)
        elif backbone == "gat":
            self.encoder = GATEncoder(node_in_feats, emb_dim, num_layers, heads, dropout)
        else:
            raise NotImplementedError(f"GNN backbone '{backbone}' not implemented")
        layers, d = [], emb_dim
        for _ in range(max(1, n_mlp_layers - 1)):
            layers += [nn.Linear(d, predictor_hidden), nn.ReLU()]
            d = predictor_hidden
        layers += [nn.Linear(d, 1)]
        self.head = nn.Sequential(*layers)

    # --- meta contract ---------------------------------------------------------
    def task_context(self, chrom_int_row, chrom_float_row):
        return None  # metadata-free: no condition context

    def _readout(self, h: torch.Tensor, batch: torch.Tensor, n_graphs: int) -> torch.Tensor:
        idx = batch.unsqueeze(1).expand(-1, h.size(1))
        out = h.new_zeros(n_graphs, h.size(1))
        return out.scatter_reduce(0, idx, h, reduce=self.readout_mode, include_self=False)

    def predict(self, graphs: List[Optional[dict]], z=None, device=None) -> torch.Tensor:
        device = device if device is not None else next(self.parameters()).device
        xs, eis, eas, batch, slots = [], [], [], [], []
        node_off, v = 0, 0
        for bi, g in enumerate(graphs):
            if g is None:
                continue
            n = g["n_node"]
            xs.append(torch.as_tensor(g["node_attr"], dtype=torch.float32, device=device))
            if g["edge_index"].shape[1] > 0:
                eis.append(torch.as_tensor(g["edge_index"], dtype=torch.long, device=device) + node_off)
                eas.append(torch.as_tensor(g["edge_attr"], dtype=torch.float32, device=device))
            batch.append(torch.full((n,), v, dtype=torch.long, device=device))
            slots.append(bi)
            node_off += n
            v += 1
        B = len(graphs)
        if v == 0:
            return torch.zeros(B, device=device)
        x = torch.cat(xs, 0)
        edge_index = torch.cat(eis, 1) if eis else torch.zeros((2, 0), dtype=torch.long, device=device)
        edge_attr = torch.cat(eas, 0) if eas else None
        h = self.encoder(x, edge_index, edge_attr)
        g_emb = self._readout(h, torch.cat(batch, 0), v)
        pv = self.head(g_emb).squeeze(-1)
        return torch.zeros(B, device=device).index_add(0, torch.as_tensor(slots, device=device), pv)

    def forward(self, graphs, z=None, device=None):
        return self.predict(graphs, z, device=device)

    def head_param_names(self) -> List[str]:
        return [n for n, _ in self.named_parameters() if n.startswith(self.HEAD_PREFIX)]

    def encoder_param_names(self) -> List[str]:
        return [n for n, _ in self.named_parameters() if n.startswith("encoder.")]

    def condition_param_names(self) -> List[str]:
        return []  # metadata-free: no condition pathway


# --- target adaptation fine-tune (pure-torch; mirrors the GRT fit loop) -------------------
def gnn_finetune(model, train, val, test, device, lr, epochs, patience,
                 rt_mean, rt_std, freeze_encoder, batch_size=64, grad_clip=1.0, verbose=False):
    """train/val/test: lists of (graph_dict, normalized_label). Freezes the encoder when
    ``freeze_encoder`` (ANIL-consistent). Returns (y_true, y_pred, train_sec) in RT units."""
    if freeze_encoder:
        for n, p in model.named_parameters():
            if n.startswith("encoder."):
                p.requires_grad_(False)
        n_tr = sum(p.requires_grad for p in model.parameters())
        if verbose:
            print(f"[gnn] frozen encoder: {n_tr} tensors trainable")
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5, min_lr=1e-7)
    huber = nn.HuberLoss(delta=1.0)   # Huber (delta=1): robust to RT outliers, matches the paper

    def run(data):
        model.eval()
        ys, ps = [], []
        with torch.no_grad():
            for i in range(0, len(data), batch_size):
                chunk = data[i:i + batch_size]
                ps.append(model.predict([d[0] for d in chunk], None, device).cpu())
                ys.append(torch.tensor([d[1] for d in chunk], dtype=torch.float32))
        return torch.cat(ys), torch.cat(ps)

    best, best_state, noimp, t0 = float("inf"), None, 0, time.time()
    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(len(train)).tolist()
        for i in range(0, len(train), batch_size):
            idx = perm[i:i + batch_size]
            gs = [train[j][0] for j in idx]
            yy = torch.tensor([train[j][1] for j in idx], dtype=torch.float32, device=device)
            opt.zero_grad()
            loss = huber(model.predict(gs, None, device), yy)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
        yv, pv = run(val)
        vloss = huber(pv, yv).item()
        sched.step(vloss)
        if vloss < best:
            best, best_state, noimp = vloss, copy.deepcopy(model.state_dict()), 0
        else:
            noimp += 1
            if noimp >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    yt, pt = run(test)
    return (yt.numpy() * rt_std + rt_mean), (pt.numpy() * rt_std + rt_mean), time.time() - t0
