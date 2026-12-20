"""Optional end-to-end check of target adaptation from a saved initialization."""

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import yaml

pytest.importorskip("rdkit")
pytest.importorskip("pandas")

from timp.data.evaluate import compute_metrics
from timp.data.utils import canonicalize_and_dedup, cv_split, normalize_rt
from timp.data.grt_dataset import GraphormerRTDataset, collate_fn
from timp.models.chrom_encoder import get_chrom_features
from timp.models.grt_wrapper import GraphormerRTWrapper, eval_epoch, fit, load_checkpoint
from timp.timp_integration import load_target_tsv


def run_smoke_integration(target_id, config, options, device, initialization_checkpoint):
    """Run one small target-adaptation pass from a RepoRT TSV and saved initialization."""
    smiles, rt = load_target_tsv(target_id, config["repo_rt_root"])
    canon_smiles, canon_rt, _ = canonicalize_and_dedup(smiles, rt)
    print(f"[integration/smoke] target {target_id}: {len(canon_smiles)} compounds")
    chrom_float, chrom_int = get_chrom_features(target_id, config["repo_rt_root"])
    train_idx, test_idx = cv_split(canon_smiles, 0, max(2, options.n_folds), options.seed, options.split)
    rt_mean, rt_std = normalize_rt(canon_rt[train_idx])
    val_n = max(1, int(len(train_idx) * config.get("val_ratio", 0.1)))
    perm = torch.randperm(len(train_idx)).numpy()
    inner_val, inner_train = train_idx[perm[:val_n]], train_idx[perm[val_n:]]
    mk = lambda idx: GraphormerRTDataset(canon_smiles, canon_rt, chrom_float, chrom_int,
                                         rt_mean, rt_std, indices=idx)
    from torch.utils.data import DataLoader
    bs = min(options.batch_size, len(inner_train))
    train_loader = DataLoader(mk(inner_train), batch_size=bs, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(mk(inner_val), batch_size=bs, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(mk(test_idx), batch_size=bs, shuffle=False, collate_fn=collate_fn)
    model = GraphormerRTWrapper(
        emb_dim=config["emb_dim"], n_heads=config["n_heads"], n_layers=config["n_encoder_layers"],
        n_mlp_layers=config["n_mlp_layers"], attn_dropout=config["attention_dropout"],
        dropout=config["dropout"]).to(device)
    load_checkpoint(model, initialization_checkpoint, strict=True)
    print("[integration/smoke] loaded meta-init into live GRT (strict=True) ✓")
    opt = torch.optim.Adam(model.parameters(), lr=config.get("finetune_lr", 5e-5))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5, min_lr=1e-7)
    fold_ckpt = os.path.join(options.meta_dir, f"tmp_smoke_{target_id}.pt")
    fit(model, train_loader, val_loader, opt, sched, device, max_epochs=options.finetune_epochs,
        patience=options.finetune_epochs, checkpoint_path=fold_ckpt, rt_mean=rt_mean,
        rt_std=rt_std, verbose=options.verbose)
    load_checkpoint(model, fold_ckpt, strict=True)
    y_true, y_pred, _ = eval_epoch(model, test_loader, device, rt_mean, rt_std)
    if os.path.exists(fold_ckpt):
        os.remove(fold_ckpt)
    metrics = compute_metrics(y_true, y_pred)
    print(f"[integration/smoke] fold0: MAE={metrics['MAE']:.2f} MedAE={metrics['MedAE']:.2f} R2={metrics['R2']:.4f}")
    return metrics

def test_target_adaptation_smoke():
    """Optionally exercise the initialization-to-target adaptation path with local RepoRT data.

    Set TIMP_SMOKE_TARGET and TIMP_SMOKE_CHECKPOINT to enable this data-dependent test.
    """
    target_id = os.environ.get("TIMP_SMOKE_TARGET")
    checkpoint = os.environ.get("TIMP_SMOKE_CHECKPOINT")
    if not target_id or not checkpoint:
        pytest.skip("set TIMP_SMOKE_TARGET and TIMP_SMOKE_CHECKPOINT for the integration smoke test")

    repo_root = Path(__file__).resolve().parents[1]
    config_path = os.environ.get("TIMP_CONFIG", repo_root / "scripts" / "config_timp.yaml")
    with open(config_path) as stream:
        config = yaml.safe_load(stream)
    options = SimpleNamespace(
        n_folds=int(os.environ.get("TIMP_SMOKE_FOLDS", "2")),
        seed=int(os.environ.get("TIMP_SMOKE_SEED", "42")),
        split=os.environ.get("TIMP_SMOKE_SPLIT", "random"),
        batch_size=int(os.environ.get("TIMP_SMOKE_BATCH_SIZE", "8")),
        meta_dir=os.environ.get("TIMP_SMOKE_TMP_DIR", "."),
        finetune_epochs=int(os.environ.get("TIMP_SMOKE_EPOCHS", "2")),
        verbose=False,
    )
    run_smoke_integration(target_id, config, options, torch.device("cpu"), checkpoint)
