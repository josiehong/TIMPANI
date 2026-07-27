"""
Wang 2023 MDC-ANN: multi-representation combination + adaptive MLP + TL from SMRT.

Fully independent implementation — uses wang2023/gnn_encoder.py for MG features,
no imports from yang2021/.

Pipeline:
  0. (Optional) Pretrain GNN-RT on D1 in-silico HILIC data to extract MG features
  1. Pre-train 7 adaptive MLPs on SMRT (one per combination of {MF, MD, MG})
  2. For each target dataset:
     a. Combination selection: fine-tune each of 7 models (10× random splits),
        pick combination with lowest mean val-MAE
     b. 5-fold CV: fine-tune selected combination's SMRT checkpoint on target

Usage:
    python baselines/wang2023/run.py -t report0184 --n_folds 5 -s 42 --device 0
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
from common.evaluate import compute_metrics, save_fold_result, save_summary
from wang2023.model import AdaptiveMLP, SUBSETS, concat_reprs


# ── Data loading ───────────────────────────────────────────────────────────────

def load_wang_npz(path):
    data = np.load(path, allow_pickle=True)
    smiles = list(data["smiles"])
    rt = data["rt"].astype(np.float32)
    feats = {}
    for key in ("MF", "MD", "MG"):
        if key in data and data[key].shape != ():
            feats[key] = data[key].astype(np.float32)
        else:
            feats[key] = None
    return smiles, rt, feats


def get_available_subsets(feats):
    """Return only subsets whose representations are all available."""
    available = [k for k, v in feats.items() if v is not None]
    return [s for s in SUBSETS if all(r in available for r in s)]


# ── Training helpers ───────────────────────────────────────────────────────────

def make_tensor_loader(X, y, batch_size, shuffle, device):
    X_t = torch.from_numpy(X).to(device)
    y_t = torch.from_numpy(y.astype(np.float32)).to(device)
    ds = TensorDataset(X_t, y_t)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    total = 0.0
    for xb, yb in loader:
        optimizer.zero_grad()
        pred = model(xb)
        loss = criterion(pred, yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * xb.shape[0]
    return total / sum(xb.shape[0] for xb, _ in loader)


def eval_pred(model, X_t, device):
    model.eval()
    with torch.no_grad():
        return model(X_t.to(device)).cpu().numpy()


def finetune_model(model, X_tr, y_tr, X_val, y_val, rt_mean, rt_std, cfg, device):
    """Fine-tune model; return best val MAE and best state dict."""
    loader_tr = make_tensor_loader(X_tr, y_tr, cfg["finetune_batch_size"], True, device)
    X_val_t = torch.from_numpy(X_val).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["finetune_lr"])
    criterion = nn.MSELoss()

    best_val_mae = float("inf")
    best_state = None
    no_improve = 0

    for epoch in range(1, cfg["finetune_epochs"] + 1):
        train_one_epoch(model, loader_tr, optimizer, criterion)
        pred_norm = eval_pred(model, X_val_t, device)
        pred_orig = pred_norm * rt_std + rt_mean
        val_mae = float(np.mean(np.abs(pred_orig - y_val * rt_std - rt_mean
                                       if False else pred_orig - (y_val * rt_std + rt_mean))))
        # y_val is already normalized; compare in original units
        y_val_orig = y_val * rt_std + rt_mean
        val_mae = float(np.mean(np.abs(pred_orig - y_val_orig)))
        if val_mae < best_val_mae:
            best_val_mae = val_mae
            no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
        if no_improve >= cfg["finetune_patience"]:
            break

    if best_state:
        model.load_state_dict(best_state)
    return best_val_mae


# ── Pretrain 7 SMRT models ─────────────────────────────────────────────────────

def pretrain_smrt_models(smrt_feats, smrt_rt, available_subsets, cfg, device, ckpt_dir):
    """Pre-train one adaptive MLP per available representation subset on SMRT."""
    smrt_mean, smrt_std = normalize_rt(smrt_rt)
    y_norm = (smrt_rt - smrt_mean) / smrt_std

    ckpts = {}
    for subset in available_subsets:
        subset_name = "+".join(subset)
        ckpt_path = os.path.join(ckpt_dir, f"wang2023_smrt_{subset_name}.pt")
        ckpts[subset] = ckpt_path
        if os.path.exists(ckpt_path):
            print(f"  [wang2023] Subset {subset_name}: checkpoint exists, skipping")
            continue

        X = concat_reprs(smrt_feats, subset)
        in_size = X.shape[1]
        model = AdaptiveMLP(in_size).to(device)
        loader = make_tensor_loader(X, y_norm, cfg["batch_size"], True, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["smrt_lr"])
        criterion = nn.MSELoss()

        print(f"  [wang2023] Pretraining on SMRT, subset={subset_name}, input_size={in_size}",
              flush=True)
        best_loss = float("inf")
        no_improve = 0
        for epoch in range(1, cfg["smrt_epochs"] + 1):
            loss = train_one_epoch(model, loader, optimizer, criterion)
            if loss < best_loss:
                best_loss = loss
                no_improve = 0
                torch.save({"model": model.state_dict(), "smrt_mean": smrt_mean,
                             "smrt_std": smrt_std, "in_size": in_size}, ckpt_path)
            else:
                no_improve += 1
            if epoch % 10 == 0 or no_improve >= cfg["smrt_patience"]:
                print(f"    epoch {epoch:3d}  loss={loss:.6f}  best={best_loss:.6f}"
                      f"  no_improve={no_improve}", flush=True)
            if no_improve >= cfg["smrt_patience"]:
                break
        print(f"  [wang2023] Subset {subset_name} done (epoch {epoch}, best_loss={best_loss:.6f})",
              flush=True)

    return ckpts


# ── Combination selection ──────────────────────────────────────────────────────

def select_best_subset(tgt_feats, tgt_rt, available_subsets, ckpts,
                       cfg, device, n_repeats=10, seed=42):
    """
    Evaluate each representation subset via n_repeats random 90/10 splits.
    Return the subset with the lowest mean val-MAE.
    """
    rng = np.random.RandomState(seed)
    n = len(tgt_rt)
    subset_maes = {}

    for subset in available_subsets:
        X = concat_reprs(tgt_feats, subset)
        ckpt_path = ckpts[subset]
        if not os.path.exists(ckpt_path):
            continue
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        smrt_mean = ckpt["smrt_mean"]
        smrt_std = ckpt["smrt_std"]
        in_size = ckpt["in_size"]

        mae_list = []
        for _ in range(n_repeats):
            perm = rng.permutation(n)
            val_size = max(1, int(0.1 * n))
            val_idx = perm[:val_size]
            tr_idx = perm[val_size:]

            rt_mean, rt_std = normalize_rt(tgt_rt[tr_idx])
            y_tr_norm = (tgt_rt[tr_idx] - rt_mean) / rt_std

            model = AdaptiveMLP(in_size).to(device)
            model.load_state_dict(ckpt["model"])
            # Reset output layer
            nn.init.xavier_uniform_(model.output.weight)
            nn.init.zeros_(model.output.bias)

            X_tr = X[tr_idx]
            X_val = X[val_idx]
            mae = finetune_model(model, X_tr, y_tr_norm, X_val, tgt_rt[val_idx],
                                  rt_mean, rt_std, cfg, device)
            mae_list.append(mae)

        subset_maes[subset] = np.mean(mae_list)

    best_subset = min(subset_maes, key=subset_maes.get)
    print(f"  [wang2023] Best subset: {'+'.join(best_subset)} "
          f"(val MAE={subset_maes[best_subset]:.4f})")
    return best_subset


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Wang 2023 MDC-ANN baseline")
    parser.add_argument("-t", "--target", required=True)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("-s", "--seed", type=int, default=42)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--data_dir", default="baselines/wang2023/data")
    parser.add_argument("--checkpoint_dir", default="baselines/wang2023/checkpoints")
    parser.add_argument("--results_dir", default="baselines/results")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"[wang2023] Target: {args.target} | Device: {device}")

    os.makedirs(args.checkpoint_dir, exist_ok=True)

    cfg = {
        "smrt_lr": 1e-3,
        "smrt_epochs": 200,
        "smrt_patience": 20,
        "batch_size": 256,
        "finetune_lr": 1e-3,
        "finetune_epochs": 500,
        "finetune_patience": 30,
        "finetune_batch_size": 64,
        "selection_repeats": 10,
        "val_ratio": 0.1,
    }

    # ── Step 1: Load SMRT features ────────────────────────────────────────────
    smrt_path = os.path.join(args.data_dir, "SMRT_wang2023.npz")
    if not os.path.exists(smrt_path):
        print(f"[wang2023] SMRT features not found: {smrt_path}")
        print("  Run: python baselines/wang2023/preprocess.py --datasets SMRT [--yang_ckpt ...]")
        return
    smrt_smiles, smrt_rt, smrt_feats = load_wang_npz(smrt_path)
    print(f"[wang2023] SMRT: {len(smrt_smiles)} compounds")

    available_subsets = get_available_subsets(smrt_feats)
    print(f"[wang2023] Available subsets: {['+'.join(s) for s in available_subsets]}")

    # ── Step 2: Pre-train 7 SMRT models ──────────────────────────────────────
    ckpts = pretrain_smrt_models(smrt_feats, smrt_rt, available_subsets,
                                  cfg, device, args.checkpoint_dir)

    # ── Step 3: Load target features ─────────────────────────────────────────
    tgt_path = os.path.join(args.data_dir, f"{args.target}_wang2023.npz")
    if not os.path.exists(tgt_path):
        print(f"[wang2023] Target features not found: {tgt_path}")
        print(f"  Run: python baselines/wang2023/preprocess.py --datasets {args.target} ...")
        return
    tgt_smiles, tgt_rt, tgt_feats = load_wang_npz(tgt_path)
    print(f"[wang2023] {args.target}: {len(tgt_smiles)} compounds")

    # Use same available subsets (filter to those available in both SMRT and target)
    available_subsets = get_available_subsets(tgt_feats)

    # ── Step 4: Combination selection ────────────────────────────────────────
    best_subset = select_best_subset(
        tgt_feats, tgt_rt, available_subsets, ckpts, cfg, device,
        n_repeats=cfg["selection_repeats"], seed=args.seed,
    )
    ckpt_path = ckpts[best_subset]
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    in_size = ckpt["in_size"]

    # ── Step 5: 5-fold CV with best subset ───────────────────────────────────
    n = len(tgt_smiles)
    X_tgt = concat_reprs(tgt_feats, best_subset)

    for fold_id in range(args.n_folds):
        train_idx, test_idx = kfold_split(n, cv_id=fold_id,
                                           n_splits=args.n_folds, seed=42)
        train_sub_idx, val_sub_idx = random_val_split(train_idx,
                                                       val_ratio=cfg["val_ratio"],
                                                       seed=args.seed)
        rt_mean, rt_std = normalize_rt(tgt_rt[train_idx])
        y_tr_norm = (tgt_rt[train_sub_idx] - rt_mean) / rt_std

        model = AdaptiveMLP(in_size).to(device)
        model.load_state_dict(ckpt["model"])
        nn.init.xavier_uniform_(model.output.weight)
        nn.init.zeros_(model.output.bias)

        t0 = time.time()
        finetune_model(model, X_tgt[train_sub_idx], y_tr_norm,
                        X_tgt[val_sub_idx], tgt_rt[val_sub_idx],
                        rt_mean, rt_std, cfg, device)
        train_sec = time.time() - t0

        # Inference on test set
        model.eval()
        t0 = time.time()
        with torch.no_grad():
            pred_norm = model(torch.from_numpy(X_tgt[test_idx]).to(device)).cpu().numpy()
        infer_sec = time.time() - t0

        y_pred = pred_norm * rt_std + rt_mean
        metrics = compute_metrics(tgt_rt[test_idx], y_pred)

        print(f"  [wang2023] {args.target} fold {fold_id}: "
              f"MAE={metrics['MAE']:.4f}, R2={metrics['R2']:.4f} | {train_sec:.1f}s")

        save_fold_result(args.results_dir, "wang2023", args.target,
                         fold_id, metrics, train_sec, infer_sec)

    save_summary(args.results_dir, "wang2023", args.target)
    print(f"[wang2023] Done: {args.target}")


if __name__ == "__main__":
    main()
