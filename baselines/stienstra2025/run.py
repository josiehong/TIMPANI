"""
Stienstra 2025 — Graphormer-RT baseline runner.

Architecture: Graphormer with global chromatography node.
Reference: Stienstra et al. Anal. Chem. 2025, 97, 4461–4472.
GitHub: https://github.com/HopkinsLaboratory/Graphormer-RT

Training strategy (two pretrained models — the matched pool shared with TIMPANI):
  - RP model: pretrain on RepoRT RP datasets EXCLUDING the RP targets + the union of their
    near-duplicates (leakage). HILIC model: same over HILIC. Exclusions come from the per-mode
    file results_screen/pool_exclusion_mode.json (see scripts/compute_pool_exclusion.py).
  For each target: load mode-matched checkpoint, 5-fold CV fine-tune, record metrics.

Usage:
  # Run all 13 benchmark targets (default)
  python baselines/stienstra2025/run.py -s 42 --n_folds 5 --device 0

  # Run a single target
  python baselines/stienstra2025/run.py -t report0264 -s 42 --n_folds 5 --device 0

  # Skip pretraining (use existing checkpoints)
  python baselines/stienstra2025/run.py -t report0264 --skip_pretrain --device 0
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset, random_split

# ---------------------------------------------------------------------------
# Path setup — allow running from project root or from baselines/stienstra2025/
# ---------------------------------------------------------------------------
_HERE = Path(__file__).parent
_BASELINES = _HERE.parent
_ROOT = _BASELINES.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_BASELINES))

from timp.data.utils import (
    canonicalize_and_dedup,
    kfold_split,
    load_smiles_and_rt,
    normalize_rt,
    random_val_split,
)
from timp.data.evaluate import Timer, compute_metrics, save_fold_result, save_summary
from timp.models.chrom_encoder import (
    ChromEncoder,
    build_chrom_feature_map,
    get_chrom_features,
    load_dataset_metadata,
    TOTAL_FLOAT_DIM,
    TOTAL_INT_DIM,
    extract_chrom_features,
)
from timp.data.grt_dataset import (
    GraphormerRTDataset,
    MultiDatasetPool,
    build_pretrain_pool,
    collate_fn,
)
from timp.models.graphormer_rt import GraphormerRT
from timp.models.grt_wrapper import (
    GraphormerRTWrapper,
    eval_epoch,
    fit,
    load_checkpoint,
    save_checkpoint,
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
METHOD = "stienstra2025"
# 14 benchmark targets (10 TL-difficult + 4 TL-easy); see config_timp.yaml.
HILIC_TARGETS = {"report0027", "report0183", "report0185"}   # 0027 kept: 104 compounds after void removal (>=100)
RP_TARGETS = {
    "report0262", "report0263", "report0264", "report0382", "report0401", "report0402",
    "report0420",                                              # TL-difficult (0432/0435 dropped: <100 compounds after non-eluting removal)
    "report0327", "report0390", "report0391", "report0397",    # TL-easy
}
ALL_TARGETS = sorted(HILIC_TARGETS | RP_TARGETS)
POOL_EXCLUSION_MODE = "results_screen/pool_exclusion_mode.json"   # per-mode matched-pool exclusion


def load_config(cfg_path: str) -> dict:
    with open(cfg_path) as f:
        return yaml.safe_load(f)


def get_npz_path(dataset_id: str, data_dir: str) -> str:
    return os.path.join(data_dir, f"dataset_graph_{dataset_id}.npz")


def build_model(cfg: dict) -> GraphormerRTWrapper:
    return GraphormerRTWrapper(
        emb_dim=cfg.get("emb_dim", 512),
        n_heads=cfg.get("n_heads", 64),
        n_layers=cfg.get("n_encoder_layers", 8),
        n_mlp_layers=cfg.get("n_mlp_layers", 4),
        attn_dropout=cfg.get("attention_dropout", 0.15),
        dropout=cfg.get("dropout", 0.05),
    )


# ---------------------------------------------------------------------------
# Pretraining
# ---------------------------------------------------------------------------

def pretrain_model(
    mode: str,
    cfg: dict,
    data_dir: str,
    repo_rt_root: str,
    checkpoint_path: str,
    device: torch.device,
    seed: int,
    exclude_ids: List[str],
    verbose: bool = True,
):
    """
    Pretrain a Graphormer-RT model on all RepoRT datasets of the given mode, excluding the
    matched-pool exclusion set (all same-mode targets + the union of their near-duplicates).
    """
    if os.path.exists(checkpoint_path):
        print(f"[pretrain] Checkpoint already exists at {checkpoint_path}, skipping.")
        return

    print(f"\n{'='*60}")
    print(f"[pretrain] Building {mode.upper()} pretraining pool (excluding {len(exclude_ids)} datasets) ...")

    smiles_list, rt_array, chrom_feats, dataset_labels = build_pretrain_pool(
        mode=mode,
        exclude_ids=list(exclude_ids),
        repo_rt_root=repo_rt_root,
        data_dir=data_dir,
        max_per_ds=cfg.get("max_compounds_per_dataset", 0),
    )

    if len(smiles_list) == 0:
        print(f"[pretrain] WARNING: empty {mode.upper()} pool, skipping pretraining.")
        return

    print(f"[pretrain] Pool size: {len(smiles_list)} compounds")

    rt_mean, rt_std = normalize_rt(rt_array)

    # Train/val split (90/10)
    n = len(smiles_list)
    torch.manual_seed(seed)
    perm = torch.randperm(n).numpy()
    n_val = max(1, int(n * cfg.get("val_ratio", 0.1)))
    val_idx = perm[:n_val]
    train_idx = perm[n_val:]

    train_ds = MultiDatasetPool(
        smiles_list, rt_array, dataset_labels, chrom_feats,
        rt_mean=rt_mean, rt_std=rt_std, indices=train_idx,
    )
    val_ds = MultiDatasetPool(
        smiles_list, rt_array, dataset_labels, chrom_feats,
        rt_mean=rt_mean, rt_std=rt_std, indices=val_idx,
    )

    batch_size = cfg.get("batch_size", 64)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    model = build_model(cfg).to(device)

    lr_key = "pretrain_lr_hilic" if mode == "hilic" else "pretrain_lr_rp"
    lr = cfg.get(lr_key, 1e-4)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=10, factor=0.5, min_lr=1e-6
    )

    best_val_loss, train_sec = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        max_epochs=cfg.get("pretrain_epochs", 250),
        patience=cfg.get("early_stopping_patience", 20),
        checkpoint_path=checkpoint_path,
        rt_mean=rt_mean,
        rt_std=rt_std,
        verbose=verbose,
    )

    # Also save normalization stats alongside checkpoint
    stats_path = checkpoint_path.replace(".pt", "_stats.npz")
    np.savez(stats_path, rt_mean=rt_mean, rt_std=rt_std)
    print(f"[pretrain] Done. Best val loss={best_val_loss:.4f}, time={train_sec:.1f}s")
    print(f"[pretrain] Checkpoint: {checkpoint_path}")


# ---------------------------------------------------------------------------
# Fine-tuning + evaluation (5-fold CV)
# ---------------------------------------------------------------------------

def _degrade_meta(chrom_float, chrom_int, rate, mode, seed):
    """Metadata-robustness ablation: simulate missing target metadata.

    RepoRT metadata is stored per-dataset and is frequently INCOMPLETE (43% of datasets miss
    >=1 of 8 condition fields; 22% miss a load-bearing one). We remove a ``rate`` fraction of the
    target's metadata at fine-tune AND eval, so the comparison is the realistic "deploy on a target
    whose method is only partially documented" regime (GIN+TIMPANI, which never uses metadata, is
    rate-invariant).
      mode='field'  : remove whole semantic FIELDS (gradient, eluent pH, column length / i.d. /
                      particle / dead-time / temperature / flow, additives, manufacturer, USP --
                      11 total), replacing each removed field with the model's genuine missing-field
                      imputation (extract_chrom_features on an empty row). rate = fraction of the 11
                      fields absent. Faithful "k of 11 metadata fields missing" simulation. PREFERRED.
      mode='default': per-DIMENSION default imputation (rougher: can split multi-hot categoricals).
      mode='zero'   : per-dimension zero-fill; injects out-of-distribution values (0 mm / 0 K) for
                      physical fields -- corruption, not "missing". Reference only.
      mode='shuffle': corrupted fields -> values permuted within the vector (wrong condition).
    Returns degraded copies; rate=0 is the untouched clean baseline."""
    if rate <= 0:
        return chrom_float, chrom_int
    rng = np.random.RandomState(seed)
    cf, ci = chrom_float.copy(), chrom_int.copy()
    df, di = len(cf), len(ci)

    if mode in ("field", "default"):
        import pandas as pd
        from timp.models.chrom_encoder import (
            extract_chrom_features, N_ADDITIVES, N_MANUFACTURERS, N_USP_CODES,
        )
        def_f, def_i = extract_chrom_features(pd.Series(dtype=object), None)

    if mode == "field":
        A = 2 * N_ADDITIVES
        fields = [                       # (vector, start, stop) for each semantic metadata field
            ("f", 0, 7),                                 # gradient program
            ("f", 7, 9),                                 # eluent pH (channels A, B)
            ("f", 9, 10),                                # column length
            ("f", 10, 11),                               # column i.d.
            ("f", 11, 12),                               # particle size
            ("f", 12, 13),                               # dead time
            ("f", 13, 14),                               # temperature
            ("f", 14, 15),                               # flow rate
            ("i", 0, A),                                 # additives (channels A+B)
            ("i", A, A + N_MANUFACTURERS),               # column manufacturer
            ("i", A + N_MANUFACTURERS, A + N_MANUFACTURERS + N_USP_CODES),  # USP code
        ]
        kf = int(round(rate * len(fields)))
        for fi in rng.choice(len(fields), size=kf, replace=False):
            vec, a, b = fields[fi]
            if vec == "f": cf[a:b] = def_f[a:b]
            else:          ci[a:b] = def_i[a:b]
        return cf.astype(np.float32), ci.astype(np.float32)

    # per-dimension modes (default / zero / shuffle)
    k = int(round(rate * (df + di)))
    for j in rng.choice(df + di, size=k, replace=False):
        if j < df:
            if mode == "zero":      cf[j] = 0.0
            elif mode == "default": cf[j] = def_f[j]
            else:                   cf[j] = cf[rng.randint(df)]   # shuffle
        else:
            if mode == "zero":      ci[j - df] = 0.0
            elif mode == "default": ci[j - df] = def_i[j - df]
            else:                   ci[j - df] = ci[rng.randint(di)]
    return cf.astype(np.float32), ci.astype(np.float32)


def run_target(
    target_id: str,
    cfg: dict,
    data_dir: str,
    repo_rt_root: str,
    results_dir: str,
    device: torch.device,
    seed: int,
    n_folds: int,
    pretrain_ckpt: str,
    verbose: bool = True,
    degrade_rate: float = 0.0,
    degrade_mode: str = "zero",
    method_label: str = METHOD,
):
    """
    5-fold CV fine-tune and evaluate on a single target dataset.
    """
    print(f"\n{'='*60}")
    print(f"[{METHOD}] Target: {target_id}")

    npz_path = get_npz_path(target_id, data_dir)
    if not os.path.exists(npz_path):
        print(f"[{METHOD}] ERROR: NPZ not found: {npz_path}")
        return

    # Load data
    smiles_list, rt_array = load_smiles_and_rt(npz_path)
    canon_smiles, canon_rt, _ = canonicalize_and_dedup(smiles_list, rt_array)
    n = len(canon_smiles)
    print(f"[{METHOD}] Loaded {n} compounds after dedup")

    # Load chromatographic metadata (real RepoRT column + gradient + eluent features)
    chrom_float, chrom_int = get_chrom_features(target_id, repo_rt_root)
    if degrade_rate > 0:                     # metadata-robustness ablation (missing/unreliable metadata)
        chrom_float, chrom_int = _degrade_meta(chrom_float, chrom_int, degrade_rate, degrade_mode, seed)
        print(f"[{METHOD}] metadata degraded: mode={degrade_mode} rate={degrade_rate} "
              f"-> label {method_label}")

    # NOTE: fine-tune + eval use per-fold, train-only normalization (rt_mean/rt_std computed
    # below from train_rt_arr). The pretrain-set stats are intentionally NOT loaded here — a
    # whole-target-set fallback (mean/std over canon_rt including the test fold) would be a
    # normalization leak if ever wired into eval. Kept out on purpose.

    os.makedirs(results_dir, exist_ok=True)

    for fold_idx in range(n_folds):
        print(f"\n  [fold {fold_idx+1}/{n_folds}]")

        # Compound-level fold split
        train_idx, test_idx = kfold_split(canon_smiles, fold_idx, n_splits=n_folds, seed=42)
        train_smi = [canon_smiles[i] for i in train_idx]
        train_rt_arr = canon_rt[train_idx]

        # Inner train/val split
        rt_mean, rt_std = normalize_rt(train_rt_arr)
        val_n = max(1, int(len(train_idx) * cfg.get("val_ratio", 0.1)))
        torch.manual_seed(seed + fold_idx)
        perm = torch.randperm(len(train_idx)).numpy()
        inner_val_idx = train_idx[perm[:val_n]]
        inner_train_idx = train_idx[perm[val_n:]]

        train_ds = GraphormerRTDataset(
            canon_smiles, canon_rt, chrom_float, chrom_int,
            rt_mean=rt_mean, rt_std=rt_std, indices=inner_train_idx,
        )
        val_ds = GraphormerRTDataset(
            canon_smiles, canon_rt, chrom_float, chrom_int,
            rt_mean=rt_mean, rt_std=rt_std, indices=inner_val_idx,
        )
        test_ds = GraphormerRTDataset(
            canon_smiles, canon_rt, chrom_float, chrom_int,
            rt_mean=rt_mean, rt_std=rt_std, indices=test_idx,
        )

        batch_size = cfg.get("batch_size", 64)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
        test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

        # Load pretrained model
        model = build_model(cfg).to(device)
        if os.path.exists(pretrain_ckpt):
            try:
                load_checkpoint(model, pretrain_ckpt, strict=True)
                print(f"  Loaded pretrained checkpoint from {pretrain_ckpt}")
            except Exception as e:
                print(f"  WARNING: could not load checkpoint ({e}), using random init")
        else:
            print(f"  WARNING: pretrain checkpoint not found at {pretrain_ckpt}, using random init")

        lr = cfg.get("finetune_lr", 5e-5)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999), eps=1e-8)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=10, factor=0.5, min_lr=1e-7
        )

        fold_ckpt = os.path.join(
            results_dir, f"tmp_{METHOD}_{target_id}_fold{fold_idx}.pt"
        )

        t_train_start = time.time()
        best_val_loss, _ = fit(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            max_epochs=cfg.get("finetune_epochs", 150),
            patience=cfg.get("early_stopping_patience", 20),
            checkpoint_path=fold_ckpt,
            rt_mean=rt_mean,
            rt_std=rt_std,
            verbose=verbose,
        )
        train_sec = time.time() - t_train_start

        # Load best model for test
        if os.path.exists(fold_ckpt):
            load_checkpoint(model, fold_ckpt, strict=True)

        t_infer_start = time.time()
        y_true, y_pred, _ = eval_epoch(model, test_loader, device, rt_mean, rt_std)
        infer_sec = time.time() - t_infer_start

        # Clean up temp checkpoint
        if os.path.exists(fold_ckpt):
            os.remove(fold_ckpt)

        metrics = compute_metrics(y_true, y_pred)
        print(f"  MAE={metrics['MAE']:.2f}s  MedAE={metrics['MedAE']:.2f}s  R²={metrics['R2']:.4f}")
        save_fold_result(
            results_dir=results_dir,
            method=method_label,
            target_dataset=target_id,
            fold=fold_idx,
            metrics=metrics,
            train_sec=train_sec,
            infer_sec=infer_sec,
        )

    save_summary(results_dir=results_dir, method=method_label, target_dataset=target_id)
    print(f"[{METHOD}] Saved results for {target_id} (label {method_label})")


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Stienstra 2025 (Graphormer-RT) baseline")
    parser.add_argument("-t", "--target", type=str, default=None,
                        help="Target dataset ID (default: run all 11)")
    parser.add_argument("-s", "--seed", type=int, default=42)
    parser.add_argument("--n_folds", type=int, default=5)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--config", type=str,
                        default=str(_HERE / "config.yaml"))
    parser.add_argument("--skip_pretrain", action="store_true",
                        help="Skip pretraining, use existing checkpoints")
    parser.add_argument("--degrade_meta_rate", type=float, default=0.0,
                        help="metadata-robustness ablation: fraction of target condition features to "
                             "degrade at fine-tune+eval (0 = clean baseline)")
    parser.add_argument("--degrade_meta_mode", choices=["field", "default", "zero", "shuffle"], default="field",
                        help="'field' = missing whole metadata fields (preferred); "
                             "'default' = per-dimension imputation; "
                             "'zero' = zero-fill (corruption for physical fields); "
                             "'shuffle' = corrupted (permuted) metadata")
    parser.add_argument("--finetune_epochs", type=int, default=None,
                        help="override the config; 0 evaluates the pre-trained model as is")
    parser.add_argument("--results_dir", type=str, default=None,
                        help="override the config's results_dir")
    parser.add_argument("--verbose", action="store_true", default=True)
    args = parser.parse_args()
    # distinct output label per degraded run so it never overwrites the clean stienstra2025 CSVs
    method_label = METHOD if args.degrade_meta_rate <= 0 else \
        f"{METHOD}_{args.degrade_meta_mode}{int(round(args.degrade_meta_rate * 100))}"

    cfg = load_config(args.config)
    if args.finetune_epochs is not None:
        cfg["finetune_epochs"] = args.finetune_epochs
    if args.results_dir is not None:
        cfg["results_dir"] = args.results_dir

    device = torch.device(
        f"cuda:{args.device}" if torch.cuda.is_available() and args.device >= 0 else "cpu"
    )
    print(f"[{METHOD}] Using device: {device}")

    # Resolve paths from project root
    data_dir = str(_ROOT / "data" / "processed_graph")
    repo_rt_root = str(_ROOT / cfg.get("repo_rt_root", "data/RepoRT/processed_data"))
    results_dir = str(_ROOT / cfg.get("results_dir", "baselines/results"))

    ckpt_rp = str(_ROOT / cfg.get("pretrain_checkpoint_rp",
                                   "baselines/stienstra2025/checkpoints/graphormer_pretrain_rp.pt"))
    ckpt_hilic = str(_ROOT / cfg.get("pretrain_checkpoint_hilic",
                                      "baselines/stienstra2025/checkpoints/graphormer_pretrain_hilic.pt"))

    os.makedirs(os.path.dirname(ckpt_rp), exist_ok=True)
    os.makedirs(os.path.dirname(ckpt_hilic), exist_ok=True)
    os.makedirs(results_dir, exist_ok=True)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Per-mode matched-pool exclusion (shared with TIMPANI); fall back to targets-only if absent.
    excl_path = _ROOT / POOL_EXCLUSION_MODE
    if excl_path.exists():
        import json
        mode_excl = json.load(open(excl_path))
        excl_rp = mode_excl.get("RP", list(RP_TARGETS))
        excl_hilic = mode_excl.get("HILIC", list(HILIC_TARGETS))
    else:
        print(f"[{METHOD}] WARNING: {excl_path} not found — excluding targets only (run "
              f"scripts/compute_pool_exclusion.py for the leakage-safe matched pool).")
        excl_rp, excl_hilic = list(ALL_TARGETS), list(ALL_TARGETS)

    # --- Pretraining ---
    if not args.skip_pretrain:
        pretrain_model("rp", cfg, data_dir, repo_rt_root, ckpt_rp, device, args.seed, excl_rp, args.verbose)
        pretrain_model("hilic", cfg, data_dir, repo_rt_root, ckpt_hilic, device, args.seed, excl_hilic, args.verbose)

    # --- Fine-tuning + evaluation ---
    targets = ALL_TARGETS if args.target is None else [args.target]

    for target_id in targets:
        if target_id not in set(ALL_TARGETS):
            print(f"[{METHOD}] WARNING: {target_id} is not in the 16-target benchmark list")
        ckpt = ckpt_hilic if target_id in HILIC_TARGETS else ckpt_rp
        run_target(
            target_id=target_id,
            cfg=cfg,
            data_dir=data_dir,
            repo_rt_root=repo_rt_root,
            results_dir=results_dir,
            device=device,
            seed=args.seed,
            n_folds=args.n_folds,
            pretrain_ckpt=ckpt,
            verbose=args.verbose,
            degrade_rate=args.degrade_meta_rate,
            degrade_mode=args.degrade_meta_mode,
            method_label=method_label,
        )


if __name__ == "__main__":
    main()
