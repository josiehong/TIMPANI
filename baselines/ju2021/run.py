"""
Ju 2021 DNNpwa-TL: pre-train weighted autoencoder DNN on SMRT, fine-tune on 11 targets.

Usage:
    python baselines/ju2021/run.py -t report0184 --n_folds 5 -s 42 --device 0
"""
import os
import sys
import argparse
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

_BASELINES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BASELINES_DIR)

from common.data_utils import kfold_split, random_val_split, normalize_rt
from common.evaluate import compute_metrics, save_fold_result, save_summary, Timer
from common.fingerprint import clean_mordred_matrix
from ju2021.model import (
    DNNpwa, WeightedAELayer, weighted_ae_loss, compute_mi_weights
)


# ── Data loading ───────────────────────────────────────────────────────────────

def load_mordred_npz(path):
    data = np.load(path, allow_pickle=True)
    smiles = list(data["smiles"])
    rt = data["rt"].astype(np.float32)
    mordred = data["mordred"].astype(np.float32)
    return smiles, rt, mordred


# ── Stacked AE pre-training ───────────────────────────────────────────────────

def train_ae_layer(ae, X_input, y_train, weights, cfg, device):
    """Train one autoencoder layer, return encoded representations."""
    ae = ae.to(device)
    X_t = torch.from_numpy(X_input).to(device)
    w_t = torch.from_numpy(weights).to(device)

    optimizer = torch.optim.Adam(ae.parameters(), lr=cfg["ae_lr"])
    ds = TensorDataset(X_t)
    loader = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True)

    for epoch in range(1, cfg["ae_epochs"] + 1):
        ae.train()
        total_loss = 0.0
        for (xb,) in loader:
            optimizer.zero_grad()
            _, x_hat = ae(xb)
            loss = weighted_ae_loss(x_hat, xb, w_t)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * xb.shape[0]

    # Encode all inputs
    ae.eval()
    with torch.no_grad():
        Z = ae.encode(X_t).cpu().numpy()
    return ae, Z


def pretrain_dnnpwa(X_smrt, y_smrt, cfg, device, save_path):
    """
    Full stacked AE pretraining on SMRT.
    Returns: (trained DNNpwa model, list of trained AE layers)
    """
    if os.path.exists(save_path):
        print(f"  [ju2021] Loading pretrained checkpoint: {save_path}")
        checkpoint = torch.load(save_path, map_location=device)
        kept_cols = checkpoint["kept_cols"]
        in_dim = len(kept_cols)
        hidden_dims = cfg["hidden_dims"]
        model = DNNpwa(in_dim, hidden_dims).to(device)
        model.load_state_dict(checkpoint["model"])
        return model, kept_cols

    # Step 1: clean Mordred
    X_clean, kept_cols = clean_mordred_matrix(X_smrt)
    print(f"  [ju2021] SMRT cleaned: {X_clean.shape[1]} features (from {X_smrt.shape[1]})")

    # Step 2: compute MI weights (first layer)
    print("  [ju2021] Computing MI weights...")
    weights = compute_mi_weights(X_clean, y_smrt)

    # Step 3: layer-wise AE pretraining
    in_dim = X_clean.shape[1]
    hidden_dims = cfg["hidden_dims"]
    ae_layers = []
    X_repr = X_clean.copy()
    current_in = in_dim
    current_weights = weights

    for k, h in enumerate(hidden_dims):
        print(f"  [ju2021] Training AE layer {k+1}/{len(hidden_dims)} ({current_in}→{h})...")
        ae = WeightedAELayer(current_in, h)
        ae, X_repr_new = train_ae_layer(ae, X_repr, y_smrt, current_weights, cfg, device)
        ae_layers.append(ae)
        # Recompute MI weights for next layer (on encoded representations)
        if k + 1 < len(hidden_dims):
            current_weights = compute_mi_weights(X_repr_new, y_smrt)
        current_in = h
        X_repr = X_repr_new

    # Step 4: build DNNpwa from AE weights
    model = DNNpwa(in_dim, hidden_dims).to(device)
    model.init_from_ae_layers(ae_layers)

    # Step 5: fine-tune full DNN on SMRT (MSE loss)
    print("  [ju2021] Fine-tuning DNNpwa on SMRT...")
    X_t = torch.from_numpy(X_clean).to(device)
    y_t = torch.from_numpy(y_smrt.astype(np.float32)).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["smrt_finetune_lr"])
    criterion = nn.MSELoss()

    n = X_clean.shape[0]
    val_size = int(0.1 * n)
    perm = np.random.RandomState(42).permutation(n)
    val_idx, train_idx = perm[:val_size], perm[val_size:]

    X_tr, y_tr = X_t[train_idx], y_t[train_idx]
    X_val, y_val = X_t[val_idx], y_t[val_idx]
    ds_tr = TensorDataset(X_tr, y_tr)
    loader_tr = DataLoader(ds_tr, batch_size=cfg["batch_size"], shuffle=True)

    best_val_mae = float("inf")
    best_state = None
    no_improve = 0
    patience = cfg.get("smrt_patience", 20)

    for epoch in range(1, cfg["smrt_epochs"] + 1):
        model.train()
        for xb, yb in loader_tr:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val).cpu().numpy()
            val_mae = float(np.mean(np.abs(val_pred - y_val.cpu().numpy())))
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
        if no_improve >= patience:
            break

    if best_state:
        model.load_state_dict(best_state)

    torch.save({"model": model.state_dict(), "kept_cols": kept_cols}, save_path)
    print(f"  [ju2021] Saved DNNpwa checkpoint: {save_path}")
    return model, kept_cols


# ── Fine-tuning ────────────────────────────────────────────────────────────────

def finetune_and_eval(model_state, kept_cols, X_target, y_target,
                      train_sub_idx, val_sub_idx, test_idx,
                      rt_mean, rt_std, cfg, device):
    """
    Fine-tune DNNpwa on a target dataset fold.
    Resets output layer, fine-tunes all parameters.
    """
    in_dim = len(kept_cols)
    hidden_dims = cfg["hidden_dims"]

    model = DNNpwa(in_dim, hidden_dims).to(device)
    model.load_state_dict(model_state)

    # Reset output layer
    nn.init.xavier_uniform_(model.output.weight)
    nn.init.zeros_(model.output.bias)

    # Apply same feature selection (kept_cols) and normalize
    X_sel = X_target[:, kept_cols]
    # Impute NaN with column median from training set
    X_train_sel = X_sel[np.concatenate([train_sub_idx, val_sub_idx])]
    col_median = np.nanmedian(X_train_sel, axis=0)
    for j in range(X_sel.shape[1]):
        mask = np.isnan(X_sel[:, j])
        if mask.any():
            X_sel[mask, j] = col_median[j]
    X_sel = np.nan_to_num(X_sel, nan=0.0)

    # Normalize RT
    y_norm = (y_target - rt_mean) / rt_std

    X_t = torch.from_numpy(X_sel.astype(np.float32)).to(device)
    y_t = torch.from_numpy(y_norm.astype(np.float32)).to(device)

    X_tr, y_tr = X_t[train_sub_idx], y_t[train_sub_idx]
    X_val, y_val = X_t[val_sub_idx], y_t[val_sub_idx]
    X_test, y_test_orig = X_t[test_idx], y_target[test_idx]

    ds_tr = TensorDataset(X_tr, y_tr)
    loader_tr = DataLoader(ds_tr, batch_size=cfg["finetune_batch_size"], shuffle=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["finetune_lr"])
    criterion = nn.MSELoss()

    best_val_mae = float("inf")
    best_state = None
    no_improve = 0
    t0 = time.time()

    for epoch in range(1, cfg["finetune_epochs"] + 1):
        model.train()
        for xb, yb in loader_tr:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_pred_norm = model(X_val).cpu().numpy()
        val_pred_orig = val_pred_norm * rt_std + rt_mean
        val_mae = float(np.mean(np.abs(val_pred_orig - y_target[val_sub_idx])))
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
        if no_improve >= cfg["finetune_patience"]:
            break

    train_sec = time.time() - t0
    if best_state:
        model.load_state_dict(best_state)

    # Inference
    model.eval()
    t0 = time.time()
    with torch.no_grad():
        test_pred_norm = model(X_test).cpu().numpy()
    infer_sec = time.time() - t0

    y_pred = test_pred_norm * rt_std + rt_mean
    metrics = compute_metrics(y_test_orig, y_pred)
    return metrics, train_sec, infer_sec


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Ju 2021 DNNpwa-TL baseline")
    parser.add_argument("-t", "--target", required=True)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("-s", "--seed", type=int, default=42)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--data_dir", default="baselines/ju2021/data")
    parser.add_argument("--checkpoint_dir", default="baselines/ju2021/checkpoints")
    parser.add_argument("--results_dir", default="baselines/results")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"[ju2021] Target: {args.target} | Device: {device}")

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    cfg = {
        "hidden_dims": [512, 256, 128],
        "ae_lr": 1e-3,
        "ae_epochs": 50,
        "smrt_finetune_lr": 1e-3,
        "smrt_epochs": 100,
        "smrt_patience": 20,
        "finetune_lr": 1e-3,
        "finetune_epochs": 500,
        "finetune_patience": 30,
        "finetune_batch_size": 64,
        "batch_size": 256,
        "val_ratio": 0.1,
        "verbose": args.verbose,
    }

    # ── Step 1: Load SMRT Mordred features ───────────────────────────────────
    smrt_path = os.path.join(args.data_dir, "SMRT_mordred.npz")
    if not os.path.exists(smrt_path):
        print(f"[ju2021] SMRT Mordred not found: {smrt_path}")
        print("  Run: python baselines/ju2021/preprocess.py --datasets SMRT --data_root data")
        return

    smrt_smiles, smrt_rt, smrt_mordred = load_mordred_npz(smrt_path)
    print(f"[ju2021] SMRT: {len(smrt_smiles)} compounds, Mordred shape: {smrt_mordred.shape}")

    # ── Step 2: Pre-train DNNpwa on SMRT ─────────────────────────────────────
    pretrain_ckpt = os.path.join(args.checkpoint_dir, "ju2021_pretrain_smrt.pt")
    model, kept_cols = pretrain_dnnpwa(smrt_mordred, smrt_rt, cfg, device, pretrain_ckpt)

    if kept_cols is None:
        # Loaded from checkpoint — need to recover kept_cols
        ckpt = torch.load(pretrain_ckpt, map_location="cpu")
        kept_cols = ckpt["kept_cols"]
    model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # ── Step 3: Load target Mordred features ─────────────────────────────────
    target_path = os.path.join(args.data_dir, f"{args.target}_mordred.npz")
    if not os.path.exists(target_path):
        print(f"[ju2021] Target Mordred not found: {target_path}")
        print(f"  Run: python baselines/ju2021/preprocess.py --datasets {args.target} --data_root data")
        return

    tgt_smiles, tgt_rt, tgt_mordred = load_mordred_npz(target_path)
    print(f"[ju2021] {args.target}: {len(tgt_smiles)} compounds")

    # ── Step 4: 5-fold CV fine-tuning ────────────────────────────────────────
    n = len(tgt_smiles)
    for fold_id in range(args.n_folds):
        train_idx, test_idx = kfold_split(n, cv_id=fold_id,
                                           n_splits=args.n_folds, seed=42)
        train_sub_idx, val_sub_idx = random_val_split(train_idx,
                                                       val_ratio=cfg["val_ratio"],
                                                       seed=args.seed)
        rt_mean, rt_std = normalize_rt(tgt_rt[train_idx])

        metrics, train_sec, infer_sec = finetune_and_eval(
            model_state, kept_cols, tgt_mordred.copy(), tgt_rt,
            train_sub_idx, val_sub_idx, test_idx,
            rt_mean, rt_std, cfg, device,
        )

        print(f"  [ju2021] {args.target} fold {fold_id}: "
              f"MAE={metrics['MAE']:.4f}, R2={metrics['R2']:.4f} | {train_sec:.1f}s")

        save_fold_result(args.results_dir, "ju2021", args.target,
                         fold_id, metrics, train_sec, infer_sec)

    save_summary(args.results_dir, "ju2021", args.target)
    print(f"[ju2021] Done: {args.target}")


if __name__ == "__main__":
    main()
