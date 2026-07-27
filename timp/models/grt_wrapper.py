"""
Training utilities for Graphormer-RT.

Provides:
  - per-molecule forward pass (no padding needed)
  - training / evaluation loops
  - checkpoint save/load
"""

from __future__ import annotations

import os
import time
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None


def _trange(n, **kwargs):
    if _tqdm is not None:
        return _tqdm(range(n), **kwargs)
    return range(n)

from timp.models.graphormer_rt import GraphormerRT
from timp.models.chrom_encoder import ChromEncoder


class GraphormerRTWrapper(nn.Module):
    """
    Combined model: ChromEncoder + GraphormerRT.
    ChromEncoder produces the global chrom node embedding per batch item.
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
        self.chrom_enc = ChromEncoder(out_dim=emb_dim)
        self.graphormer = GraphormerRT(
            emb_dim=emb_dim,
            n_heads=n_heads,
            n_layers=n_layers,
            n_mlp_layers=n_mlp_layers,
            attn_dropout=attn_dropout,
            dropout=dropout,
        )

    def forward(
        self,
        graphs: list,                         # list of graph data dicts
        chrom_int_batch: torch.Tensor,        # (B, TOTAL_INT_DIM)
        chrom_float_batch: torch.Tensor,      # (B, TOTAL_FLOAT_DIM)
    ) -> torch.Tensor:                        # (B,)
        """
        Process a batch of molecules.
        Molecules are processed one-by-one (no padding) because graph sizes vary.
        """
        device = chrom_int_batch.device
        preds = []
        for i, gd in enumerate(graphs):
            if gd is None:
                preds.append(torch.tensor(0.0, device=device))
                continue

            # Encode chromatographic context for this molecule
            ci = chrom_int_batch[i:i+1]    # (1, INT_DIM)
            cf = chrom_float_batch[i:i+1]  # (1, FLOAT_DIM)
            chrom_emb = self.chrom_enc(ci, cf).squeeze(0)  # (D,)

            # Move graph tensors to device
            atom_feats = torch.tensor(gd["atom_feats"], dtype=torch.float32, device=device)
            edge_index = torch.tensor(gd["edge_index"], dtype=torch.long, device=device)
            edge_feats = torch.tensor(gd["edge_feats"], dtype=torch.float32, device=device)
            spd_matrix = torch.tensor(gd["spd_matrix"], dtype=torch.long, device=device)
            in_deg = torch.tensor(gd["in_degrees"], dtype=torch.long, device=device)
            out_deg = torch.tensor(gd["out_degrees"], dtype=torch.long, device=device)

            pred = self.graphormer(
                atom_feats, edge_index, edge_feats, spd_matrix, in_deg, out_deg, chrom_emb
            )
            preds.append(pred)

        return torch.stack(preds)


def train_epoch(
    model: GraphormerRTWrapper,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    loss_fn=None,
) -> float:
    """Run one training epoch. Returns mean loss."""
    model.train()
    if loss_fn is None:
        loss_fn = nn.HuberLoss(delta=1.0)  # Huber (delta=1): robust to RT outliers

    total_loss = 0.0
    total_samples = 0

    for batch in loader:
        graphs, rts, chrom_floats, chrom_ints = batch
        if graphs is None:
            continue

        rts = rts.to(device)
        chrom_floats = chrom_floats.to(device)
        chrom_ints = chrom_ints.to(device)

        optimizer.zero_grad()
        preds = model(graphs, chrom_ints, chrom_floats)
        loss = loss_fn(preds, rts)  # Huber
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item() * len(rts)
        total_samples += len(rts)

    return total_loss / max(total_samples, 1)


@torch.no_grad()
def eval_epoch(
    model: GraphormerRTWrapper,
    loader: DataLoader,
    device: torch.device,
    rt_mean: float = 0.0,
    rt_std: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Evaluate on a loader.
    Returns (y_true_seconds, y_pred_seconds, val_loss_normalized).
    Denormalizes predictions using rt_mean and rt_std.
    """
    model.eval()
    loss_fn = nn.HuberLoss(delta=1.0)
    all_true, all_pred = [], []
    total_loss, total_n = 0.0, 0

    for batch in loader:
        graphs, rts, chrom_floats, chrom_ints = batch
        if graphs is None:
            continue
        rts = rts.to(device)
        chrom_floats = chrom_floats.to(device)
        chrom_ints = chrom_ints.to(device)

        preds = model(graphs, chrom_ints, chrom_floats)
        loss = loss_fn(preds, rts)
        total_loss += loss.item() * len(rts)
        total_n += len(rts)

        all_true.append(rts.cpu().numpy())
        all_pred.append(preds.cpu().numpy())

    y_true_norm = np.concatenate(all_true) if all_true else np.array([])
    y_pred_norm = np.concatenate(all_pred) if all_pred else np.array([])

    # Denormalize
    y_true = y_true_norm * rt_std + rt_mean
    y_pred = y_pred_norm * rt_std + rt_mean

    val_loss = total_loss / max(total_n, 1)
    return y_true, y_pred, val_loss


def save_checkpoint(model: GraphormerRTWrapper, path: str, extra: dict = None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    state = {"model": model.state_dict()}
    if extra:
        state.update(extra)
    torch.save(state, path)


def load_checkpoint(model: GraphormerRTWrapper, path: str, strict: bool = True):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"], strict=strict)
    return state


def fit(
    model: GraphormerRTWrapper,
    train_loader: DataLoader,
    val_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    max_epochs: int,
    patience: int,
    checkpoint_path: str,
    rt_mean: float = 0.0,
    rt_std: float = 1.0,
    verbose: bool = True,
) -> Tuple[float, float]:
    """
    Train with early stopping. Saves best checkpoint to checkpoint_path.
    Returns (best_val_loss, total_train_sec).
    """
    best_val_loss = float("inf")
    no_improve = 0
    t0 = time.time()

    epoch_iter = _trange(
        max_epochs,
        desc="epochs",
        unit="ep",
        leave=False,
        disable=not verbose,
    )

    for _i in epoch_iter:
        epoch = _i + 1
        train_loss = train_epoch(model, train_loader, optimizer, device)
        _, _, val_loss = eval_epoch(model, val_loader, device, rt_mean, rt_std)

        if scheduler is not None:
            scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            save_checkpoint(model, checkpoint_path, {"epoch": epoch, "val_loss": val_loss})
            no_improve = 0
        else:
            no_improve += 1

        if _tqdm is not None:
            epoch_iter.set_postfix(train=f"{train_loss:.3f}", val=f"{val_loss:.3f}", best=f"{best_val_loss:.3f}")
        elif verbose and epoch % 10 == 0:
            print(f"  Epoch {epoch:4d}: train={train_loss:.4f}  val={val_loss:.4f}  best={best_val_loss:.4f}")

        if no_improve >= patience:
            if verbose:
                print(f"  Early stop at epoch {epoch} (no improvement for {patience} epochs)")
            break

    total_train_sec = time.time() - t0
    return best_val_loss, total_train_sec
