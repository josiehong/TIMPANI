"""
Precompute MACCS + Mordred + MG features for SMRT and 11 targets (Wang 2023).

MG features use the self-contained gnn_encoder in this directory — no dependency
on yang2021/. The GNN-RT model must be pretrained first via wang2023/run.py
(or by passing --gnn_ckpt and --gnn_vocab to this script).

Usage:
    # MACCS + Mordred only (no GNN model needed):
    python baselines/wang2023/preprocess.py --datasets SMRT report0184 --no_mg

    # Full (with MG embeddings):
    python baselines/wang2023/preprocess.py --datasets SMRT \
        --gnn_ckpt baselines/wang2023/checkpoints/wang2023_gnn_pretrain.pt \
        --gnn_vocab baselines/wang2023/data/vocab.json
"""

import os
import sys
import argparse
import numpy as np

_BASELINES_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _BASELINES_DIR)
sys.path.insert(0, os.path.dirname(_BASELINES_DIR))

from common.data_utils import load_smiles_and_rt, canonicalize_and_dedup
from common.fingerprint import (
    compute_maccs, compute_mordred_batch, clean_mordred_matrix_5nn
)

TARGET_DATASETS = [
    "report0027", "report0183", "report0184",
    "report0263", "report0264", "report0382",
    "report0383", "report0401", "report0420",
    "report0432", "report0435",
]


def compute_mg_embeddings(smiles_list, gnn_ckpt, gnn_vocab_path, device_str="cpu"):
    """
    Extract 48-dim MG embeddings using the self-contained wang2023.gnn_encoder.
    """
    import torch
    from wang2023.gnn_encoder import (
        load_vocabulary, vocab_size, GNNRT, extract_mg_embeddings
    )

    device = torch.device(device_str)
    vocab = load_vocabulary(gnn_vocab_path)
    vs = vocab_size(vocab)
    model = GNNRT(vocab_size=vs, emb_dim=48, n_gnn_layers=10, n_fc_layers=10)
    ckpt = torch.load(gnn_ckpt, map_location="cpu")
    state = ckpt["model"] if "model" in ckpt else ckpt
    model.load_state_dict(state)
    model = model.to(device)

    return extract_mg_embeddings(smiles_list, vocab, model, device)


def preprocess_dataset(dataset_name, data_root, out_dir,
                       gnn_ckpt=None, gnn_vocab_path=None,
                       no_mg=False, mg_zero_thresh=0.6,
                       device_str="cpu", overwrite=False, n_workers=1,
                       ref_kept_cols=None):
    out_path = os.path.join(out_dir, f"{dataset_name}_wang2023.npz")
    if os.path.exists(out_path) and not overwrite:
        print(f"  Skipping {dataset_name} (already exists)")
        return

    npz_path = os.path.join(data_root, "processed_graph", f"dataset_graph_{dataset_name}.npz")
    if not os.path.exists(npz_path):
        print(f"  [warn] Not found: {npz_path}")
        return

    smiles_raw, rt_raw = load_smiles_and_rt(npz_path)
    canon_smiles, rt_array, _ = canonicalize_and_dedup(smiles_raw, rt_raw)
    n = len(canon_smiles)
    print(f"  {dataset_name}: {n} compounds")

    # MACCS (166-bit)
    print(f"    Computing MACCS...")
    try:
        from tqdm import tqdm as _tqdm
        _smiles_iter = _tqdm(canon_smiles, desc="MACCS", unit="mol")
    except ImportError:
        _smiles_iter = canon_smiles
    MF = np.stack([
        (lambda v: v if v is not None else np.zeros(166, dtype=np.float32))(compute_maccs(s))
        for s in _smiles_iter
    ], axis=0)

    # Mordred (1,470 raw → Wang 2023 cleaning: 5-NN imputation with MACCS similarity)
    print(f"    Computing Mordred (n_workers={n_workers})...")
    X_raw, _ = compute_mordred_batch(canon_smiles, n_workers=n_workers)

    if ref_kept_cols is not None:
        # Align to reference (SMRT) column selection — apply same columns, impute NaN
        print(f"\n    Aligning Mordred to reference columns ({len(ref_kept_cols)} cols)...")
        X_sel = X_raw[:, ref_kept_cols].astype(np.float32)
        col_median = np.nanmedian(X_sel, axis=0)
        for j in range(X_sel.shape[1]):
            nan_mask = np.isnan(X_sel[:, j])
            if nan_mask.any():
                X_sel[nan_mask, j] = col_median[j]
        X_sel = np.nan_to_num(X_sel, nan=0.0)
        MD = X_sel
        kept_md_cols = ref_kept_cols
        print(f"    Mordred aligned: {MD.shape[1]} features")
    else:
        print(f"\n    Cleaning Mordred (5-NN imputation)...")
        MD, kept_md_cols = clean_mordred_matrix_5nn(X_raw, MF)
        print(f"    Mordred cleaned: {MD.shape[1]} features")

    arrays = {
        "smiles": np.array(canon_smiles, dtype=object),
        "rt": rt_array,
        "MF": MF,
        "MD": MD,
        "MD_kept_cols": kept_md_cols,
    }

    # MG: 48-dim GNN-RT embeddings → filter >60% zeros
    if not no_mg and gnn_ckpt is not None and gnn_vocab_path is not None:
        print(f"    Computing MG embeddings (wang2023 GNN encoder)...")
        MG_raw = compute_mg_embeddings(canon_smiles, gnn_ckpt, gnn_vocab_path, device_str)

        zero_frac = np.mean(MG_raw == 0.0, axis=0)
        keep_mg = np.where(zero_frac <= mg_zero_thresh)[0]
        MG = MG_raw[:, keep_mg]
        print(f"    MG: {MG.shape[1]} features (from 48, after zero-filter)")
        arrays["MG"] = MG
        arrays["MG_kept_cols"] = keep_mg
    else:
        print(f"    MG: skipped")

    np.savez_compressed(out_path, **{k: v for k, v in arrays.items() if v is not None})
    print(f"  Saved: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=None)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--data_root", default="data")
    parser.add_argument("--out_dir", default="baselines/wang2023/data")
    parser.add_argument("--gnn_ckpt", default=None,
                        help="Path to pretrained wang2023 GNN checkpoint")
    parser.add_argument("--gnn_vocab", default=None,
                        help="Path to wang2023 GNN vocabulary JSON")
    parser.add_argument("--align_to", default=None,
                        help="Path to SMRT_wang2023.npz; apply its MD_kept_cols to target datasets")
    parser.add_argument("--no_mg", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--n_workers", type=int, default=8,
                        help="Parallel workers for Mordred (default: 8)")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    datasets = args.datasets or []
    if args.all:
        datasets = ["SMRT"] + TARGET_DATASETS

    # Load reference column selection if --align_to is given
    ref_kept_cols = None
    if args.align_to:
        ref_data = np.load(args.align_to, allow_pickle=True)
        ref_kept_cols = ref_data["MD_kept_cols"]
        print(f"Using reference MD columns from {args.align_to}: {len(ref_kept_cols)} cols")

    if not datasets:
        print("Specify --datasets or --all")
    else:
        try:
            from tqdm import tqdm as _tqdm
            _ds_iter = _tqdm(datasets, desc="Datasets", unit="ds")
        except ImportError:
            _ds_iter = datasets
        for ds in _ds_iter:
            print(f"\nProcessing {ds}...")
            preprocess_dataset(
                ds, args.data_root, args.out_dir,
                gnn_ckpt=args.gnn_ckpt,
                gnn_vocab_path=args.gnn_vocab,
                no_mg=args.no_mg,
                device_str=args.device,
                overwrite=args.overwrite,
                n_workers=args.n_workers,
                ref_kept_cols=ref_kept_cols,
            )
