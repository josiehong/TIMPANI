"""
Li 2025 MDL-TL: pretrain on RepoRT (mode-specific, leave-target-out), fine-tune on 11 targets.

Two pretrained models:
  - RP model: pretrained on all RepoRT RP datasets excluding {0263,0264,0382,0383,0401,0420,0432,0435}
  - HILIC model: pretrained on all RepoRT HILIC datasets excluding {0027,0183,0184}

Usage:
    python baselines/li2025/run.py -t report0184 --n_folds 5 -s 42 --device 0
"""
import os
import sys
import argparse
import glob
import time
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

_BASELINES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _BASELINES_DIR)

from common.data_utils import (
    load_smiles_and_rt, canonicalize_and_dedup, kfold_split,
    random_val_split, normalize_rt,
)
from common.evaluate import compute_metrics, save_fold_result, save_summary
from common.fingerprint import (
    compute_maccs, compute_mordred, clean_mordred_matrix
)
from li2025.cpv_encoder import CPVEncoder, load_metadata
from li2025.model import MDLModel

# ── Dataset definitions ────────────────────────────────────────────────────────

RP_TARGETS = {"report0180", "report0262", "report0263", "report0264",
              "report0382", "report0401", "report0420"}
HILIC_TARGETS = {"report0027", "report0183", "report0185"}
ALL_TARGETS = RP_TARGETS | HILIC_TARGETS


def get_mode(target):
    if target in HILIC_TARGETS:
        return "hilic"
    return "rp"


def get_report_id(dataset_name):
    """Extract integer ID from 'reportXXXX' string."""
    return int(dataset_name.replace("report", ""))


# ── Feature computation ────────────────────────────────────────────────────────

def compute_mol_features(smiles_list, mordred_clean_cols=None):
    """
    Compute MACCS + cleaned Mordred for a list of canonical SMILES.

    If mordred_clean_cols is provided (from source training set), apply same column selection.
    Otherwise, compute and clean from scratch.

    Returns
    -------
    X_mf  : (N, 166) MACCS
    X_md  : (N, D_md) cleaned Mordred
    kept_cols : np.ndarray of column indices used for Mordred cleaning
    """
    n = len(smiles_list)

    # MACCS
    X_mf = np.stack([
        (lambda v: v if v is not None else np.zeros(166, np.float32))(compute_maccs(s))
        for s in smiles_list
    ])

    # Mordred
    mordred_raw = []
    for i, smi in enumerate(smiles_list):
        if i % 1000 == 0 and n > 1000:
            print(f"    [{i}/{n}]...", end="\r")
        v = compute_mordred(smi)
        if v is None:
            v = np.full(1470, np.nan, np.float32)
        mordred_raw.append(v)
    X_raw = np.stack(mordred_raw)

    if mordred_clean_cols is not None:
        # Apply same column selection; impute NaN with column median
        X_md = X_raw[:, mordred_clean_cols].astype(np.float64)
        X_md[~np.isfinite(X_md)] = np.nan
        col_med = np.nanmedian(X_md, axis=0)
        for j in range(X_md.shape[1]):
            mask = np.isnan(X_md[:, j])
            if mask.any():
                X_md[mask, j] = col_med[j]
        X_md = X_md.astype(np.float32)
        kept_cols = mordred_clean_cols
    else:
        X_md, kept_cols = clean_mordred_matrix(X_raw)

    return X_mf, X_md, kept_cols


def build_compound_features(smiles_list, cpv_vec, mordred_clean_cols=None):
    """
    Compute X = concat(MACCS, Mordred, CPV) for each compound.
    CPV is broadcast (same for all compounds in the dataset).

    Returns (X, kept_md_cols)
    """
    X_mf, X_md, kept_md_cols = compute_mol_features(smiles_list, mordred_clean_cols)
    n = len(smiles_list)
    cpv_broadcast = np.tile(cpv_vec, (n, 1))
    X = np.concatenate([X_mf, X_md, cpv_broadcast], axis=1).astype(np.float32)
    return X, kept_md_cols


# ── Collect RepoRT datasets for pretraining ────────────────────────────────────

def find_report_datasets(data_root, mode="rp"):
    """
    Find all RepoRT subset IDs with preprocessed graph data, filtered by LC mode.

    Uses the metadata TSV chromatographic mode:
      HILIC: column.usp.code starts with "L" and column type is amide/HILIC,
             OR mobile phase has significant ACN with low %H2O at start
    For simplicity: check if the dataset's metadata TSV exists and try to detect mode
    from solvent composition (high initial ACN = HILIC indicator).

    Returns list of dataset names (e.g. ['report0001', 'report0002', ...])
    """
    graph_dir = os.path.join(data_root, "processed_graph")
    all_npz = glob.glob(os.path.join(graph_dir, "dataset_graph_report*.npz"))
    all_datasets = [os.path.basename(f).replace("dataset_graph_", "").replace(".npz", "")
                    for f in all_npz]

    # Filter to the requested mode using simple heuristic from metadata
    result = []
    for ds in all_datasets:
        report_id = get_report_id(ds)
        try:
            meta = load_metadata(data_root, report_id)
        except FileNotFoundError:
            continue
        is_hilic = _detect_hilic(meta)
        if (mode == "hilic" and is_hilic) or (mode == "rp" and not is_hilic):
            result.append(ds)
    return result


def _detect_hilic(meta):
    """
    HILIC detection using RepoRT metadata column names (column.usp.code, eluent.A.acn/meoh):
      - column.usp.code in known HILIC codes (L68, L114, L163, L120, L60)
      - OR eluent.A.acn > 50 or eluent.A.meoh > 50 (high initial organic = HILIC)
    """
    usp = str(meta.get("column.usp.code", "")).upper()
    hilic_usp = {"L68", "L114", "L163", "L120", "L60"}
    if usp in hilic_usp:
        return True

    acn_a = float(meta.get("eluent.A.acn", 0) or 0)
    meoh_a = float(meta.get("eluent.A.meoh", 0) or 0)
    if acn_a > 50 or meoh_a > 50:
        return True

    return False


# ── Pre-training ───────────────────────────────────────────────────────────────

def build_pretrain_data(source_datasets, data_root, cpv_encoder, device):
    """
    Build combined feature matrix for pretraining.

    For each source dataset: compute MACCS + Mordred + CPV, concatenate all.
    Returns (X, y, mordred_kept_cols)
    """
    all_X = []
    all_y = []
    mordred_kept_cols = None  # determined from first large dataset

    for ds in source_datasets:
        npz = os.path.join(data_root, "processed_graph", f"dataset_graph_{ds}.npz")
        if not os.path.exists(npz):
            continue
        smiles_raw, rt_raw = load_smiles_and_rt(npz)
        canon_smiles, rt_arr, _ = canonicalize_and_dedup(smiles_raw, rt_raw)

        report_id = get_report_id(ds)
        meta = load_metadata(data_root, report_id)
        cpv_vec = cpv_encoder.encode(meta, device=device)

        X_ds, kept_cols = build_compound_features(canon_smiles, cpv_vec, mordred_kept_cols)
        if mordred_kept_cols is None:
            mordred_kept_cols = kept_cols

        all_X.append(X_ds)
        all_y.append(rt_arr)

    if not all_X:
        raise ValueError("No source datasets found for pretraining")

    X = np.concatenate(all_X, axis=0)
    y = np.concatenate(all_y, axis=0)
    return X, y, mordred_kept_cols


def pretrain_model(X, y, input_size, cfg, device, save_path):
    """Pre-train MDL model on combined source data."""
    if os.path.exists(save_path):
        print(f"  [li2025] Loading pretrained checkpoint: {save_path}")
        return

    y_mean, y_std = float(np.mean(y)), float(np.std(y))
    if y_std < 1e-8:
        y_std = 1.0
    y_norm = (y - y_mean) / y_std

    model = MDLModel(input_size).to(device)
    X_t = torch.from_numpy(X).float().to(device)
    y_t = torch.from_numpy(y_norm.astype(np.float32)).to(device)

    n = X.shape[0]
    val_size = int(0.1 * n)
    perm = np.random.RandomState(42).permutation(n)
    val_idx, tr_idx = perm[:val_size], perm[val_size:]

    ds_tr = TensorDataset(X_t[tr_idx], y_t[tr_idx])
    loader = DataLoader(ds_tr, batch_size=cfg["batch_size"], shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["pretrain_lr"])
    criterion = nn.MSELoss()

    best_val = float("inf")
    no_improve = 0
    for epoch in range(1, cfg["pretrain_epochs"] + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(X_t[val_idx]).cpu().numpy()
            val_pred_orig = val_pred * y_std + y_mean
            val_mae = float(np.mean(np.abs(val_pred_orig - y[val_idx])))
        if val_mae < best_val:
            best_val = val_mae
            no_improve = 0
            torch.save({"model": model.state_dict(), "y_mean": y_mean, "y_std": y_std,
                         "input_size": input_size}, save_path)
        else:
            no_improve += 1
        if no_improve >= cfg["pretrain_patience"]:
            break

    print(f"  [li2025] Pretrained {save_path}: best_val_MAE={best_val:.4f}")


# ── Fine-tuning ────────────────────────────────────────────────────────────────

def finetune_and_eval(ckpt_path, X_tgt, y_tgt, train_sub_idx, val_sub_idx, test_idx,
                      rt_mean, rt_std, cfg, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    model = MDLModel(ckpt["input_size"]).to(device)
    model.load_state_dict(ckpt["model"])
    nn.init.xavier_uniform_(model.output.weight)
    nn.init.zeros_(model.output.bias)

    y_norm = (y_tgt - rt_mean) / rt_std
    X_t = torch.from_numpy(X_tgt).float().to(device)

    ds_tr = TensorDataset(X_t[train_sub_idx],
                           torch.from_numpy(y_norm[train_sub_idx].astype(np.float32)).to(device))
    loader = DataLoader(ds_tr, batch_size=cfg["finetune_batch_size"], shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["finetune_lr"])
    criterion = nn.MSELoss()

    X_val_t = X_t[val_sub_idx]
    best_val = float("inf")
    best_state = None
    no_improve = 0
    t0 = time.time()

    for epoch in range(1, cfg["finetune_epochs"] + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(X_val_t).cpu().numpy() * rt_std + rt_mean
        val_mae = float(np.mean(np.abs(val_pred - y_tgt[val_sub_idx])))
        if val_mae < best_val:
            best_val = val_mae
            no_improve = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            no_improve += 1
        if no_improve >= cfg["finetune_patience"]:
            break

    train_sec = time.time() - t0
    if best_state:
        model.load_state_dict(best_state)

    model.eval()
    t0 = time.time()
    with torch.no_grad():
        pred = model(X_t[test_idx]).cpu().numpy() * rt_std + rt_mean
    infer_sec = time.time() - t0

    return compute_metrics(y_tgt[test_idx], pred), train_sec, infer_sec


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Li 2025 MDL-TL baseline")
    parser.add_argument("-t", "--target", required=True)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("-s", "--seed", type=int, default=42)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--checkpoint_dir", default="baselines/li2025/checkpoints")
    parser.add_argument("--results_dir", default="baselines/results")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    mode = get_mode(args.target)
    print(f"[li2025] Target: {args.target} ({mode.upper()}) | Device: {device}")
    os.makedirs(args.checkpoint_dir, exist_ok=True)

    cfg = {
        "pretrain_lr": 1e-3,
        "pretrain_epochs": 200,
        "pretrain_patience": 20,
        "batch_size": 256,
        "finetune_lr": 1e-3,
        "finetune_epochs": 500,
        "finetune_patience": 30,
        "finetune_batch_size": 64,
        "val_ratio": 0.1,
    }

    # ── Step 1: Get source dataset pool ──────────────────────────────────────
    source_datasets = find_report_datasets(args.data_root, mode=mode)
    source_datasets = [ds for ds in source_datasets if ds not in ALL_TARGETS]
    print(f"[li2025] Source pool ({mode}): {len(source_datasets)} datasets")

    # ── Step 2: Train CPV encoder ─────────────────────────────────────────────
    cpv_ckpt = os.path.join(args.checkpoint_dir, f"li2025_cpv_{mode}.pkl")
    cpv = CPVEncoder(ae1_hidden=16, ae2_hidden=16, word2vec_dim=10)

    if os.path.exists(cpv_ckpt):
        print(f"[li2025] Loading CPV encoder: {cpv_ckpt}")
        cpv.load(cpv_ckpt)
    else:
        print(f"[li2025] Training CPV encoder on {len(source_datasets)} source datasets...")
        source_metas = []
        for ds in source_datasets:
            rid = get_report_id(ds)
            try:
                meta = load_metadata(args.data_root, rid)
                source_metas.append(meta)
            except FileNotFoundError:
                pass
        cpv.fit(source_metas, device=str(device), n_epochs=100)
        cpv.save(cpv_ckpt)
        print(f"[li2025] CPV encoder saved: {cpv_ckpt}")

    print(f"[li2025] CPV dimension: {cpv.cpv_dim}")

    # ── Step 3: Pre-train model on source pool ────────────────────────────────
    pretrain_ckpt = os.path.join(args.checkpoint_dir, f"li2025_pretrain_{mode}.pt")
    if not os.path.exists(pretrain_ckpt):
        print(f"[li2025] Building pretraining data...")
        X_src, y_src, mordred_cols = build_pretrain_data(
            source_datasets, args.data_root, cpv, device)
        print(f"[li2025] Pretraining data: {X_src.shape}")
        pretrain_model(X_src, y_src, X_src.shape[1], cfg, device, pretrain_ckpt)
        # Save Mordred column indices alongside the checkpoint
        ckpt = torch.load(pretrain_ckpt, map_location="cpu")
        ckpt["mordred_cols"] = mordred_cols
        torch.save(ckpt, pretrain_ckpt)
    else:
        print(f"[li2025] Pretrained model exists: {pretrain_ckpt}")

    ckpt = torch.load(pretrain_ckpt, map_location="cpu")
    mordred_cols = ckpt.get("mordred_cols", None)

    # ── Step 4: Encode target dataset ────────────────────────────────────────
    target_npz = os.path.join(args.data_root, "processed_graph",
                               f"dataset_graph_{args.target}.npz")
    smiles_raw, rt_raw = load_smiles_and_rt(target_npz)
    canon_smiles, rt_arr, _ = canonicalize_and_dedup(smiles_raw, rt_raw)
    print(f"[li2025] {args.target}: {len(canon_smiles)} unique compounds")

    target_id = get_report_id(args.target)
    target_meta = load_metadata(args.data_root, target_id)
    cpv_vec = cpv.encode(target_meta, device=str(device))

    print(f"[li2025] Computing target features...")
    X_tgt, _ = build_compound_features(canon_smiles, cpv_vec, mordred_cols)

    # Ensure input_size matches pretrained model
    stored_input_size = ckpt["input_size"]
    if X_tgt.shape[1] != stored_input_size:
        # Pad or trim to match
        if X_tgt.shape[1] < stored_input_size:
            X_tgt = np.pad(X_tgt, ((0, 0), (0, stored_input_size - X_tgt.shape[1])))
        else:
            X_tgt = X_tgt[:, :stored_input_size]

    # ── Step 5: 5-fold CV fine-tuning ────────────────────────────────────────
    n = len(canon_smiles)
    for fold_id in range(args.n_folds):
        train_idx, test_idx = kfold_split(n, cv_id=fold_id,
                                           n_splits=args.n_folds, seed=42)
        train_sub_idx, val_sub_idx = random_val_split(train_idx,
                                                       val_ratio=cfg["val_ratio"],
                                                       seed=args.seed)
        rt_mean, rt_std = normalize_rt(rt_arr[train_idx])

        metrics, train_sec, infer_sec = finetune_and_eval(
            pretrain_ckpt, X_tgt, rt_arr,
            train_sub_idx, val_sub_idx, test_idx,
            rt_mean, rt_std, cfg, device,
        )

        print(f"  [li2025] {args.target} fold {fold_id}: "
              f"MAE={metrics['MAE']:.4f}, R2={metrics['R2']:.4f} | {train_sec:.1f}s")
        save_fold_result(args.results_dir, "li2025", args.target,
                         fold_id, metrics, train_sec, infer_sec)

    save_summary(args.results_dir, "li2025", args.target)
    print(f"[li2025] Done: {args.target}")


if __name__ == "__main__":
    main()
