"""Target-task integration and fine-tuning for TIMPANI initializations."""

from __future__ import annotations

import glob
import os
import time

import numpy as np
import torch

from timp.data.evaluate import compute_metrics, save_fold_result, save_summary
from timp.data.utils import (canonicalize_and_dedup, cv_split, determine_thr,
                             load_smiles_and_rt, normalize_rt)
from timp.models.gnn import gnn_finetune
from timp.models.grt_wrapper import GraphormerRTWrapper, eval_epoch, fit, load_checkpoint
from timp.models.chrom_encoder import get_chrom_features
from timp.data.grt_dataset import GraphormerRTDataset, collate_fn


def load_target_tsv(target_id, repo_rt_root):
    import pandas as pd
    numeric = target_id.replace("report", "")
    files = glob.glob(os.path.join(repo_rt_root, "*", f"{numeric}_rtdata_isomeric_success.tsv"))
    if not files:
        raise SystemExit(f"[integration] no rtdata TSV for {target_id} under {repo_rt_root}")
    df = pd.read_csv(files[0], sep="\t")
    scol = "smiles.std" if "smiles.std" in df.columns else "smiles"
    rcol = "rt" if "rt" in df.columns else "RT"
    df = df[[scol, rcol]].dropna(); df.columns = ["smiles", "rt"]
    df["rt"] = pd.to_numeric(df["rt"], errors="coerce"); df = df.dropna(subset=["rt"])
    return df["smiles"].tolist(), df["rt"].values.astype(np.float32)


def load_target(target_id, config, options):
    """Load and clean target compounds and their chromatography metadata."""
    npz = os.path.join(options.data_dir, f"dataset_graph_{target_id}.npz")
    if os.path.exists(npz):
        smiles, rt = load_smiles_and_rt(npz)
    else:
        smiles, rt = load_target_tsv(target_id, config["repo_rt_root"])
    rt = np.asarray(rt, dtype=np.float32)
    thr = determine_thr(rt)
    if thr > 0:
        keep = rt > thr
        n0 = len(rt)
        smiles = [s for s, k in zip(smiles, keep) if k]
        rt = rt[keep]
        print(f"[load] {target_id}: non-eluting filter rt>{thr:.2f} kept {len(rt)}/{n0}", flush=True)
    canon_smiles, canon_rt, _ = canonicalize_and_dedup(smiles, rt)
    cf, ci = get_chrom_features(target_id, config["repo_rt_root"])
    return canon_smiles, canon_rt, cf, ci


def fine_tune_target(target_id, config, options, device, initialization_checkpoint,
                     modes=None, exclude_ids=None, *, make_model, featurize,
                     build_tl_pool, pretrain_tl):
    """Fine-tune an initialization on target folds for the non-aligned workflow."""
    from torch.utils.data import DataLoader

    canon_smiles, canon_rt, chrom_float, chrom_int = load_target(target_id, config, options)
    tgt_graphs = [featurize(s, options) for s in canon_smiles]
    os.makedirs(options.results_dir, exist_ok=True)
    n_splits = max(2, options.n_folds)
    pool_tasks = None
    if options.pool_add_target_train:
        assert options.strategy == "tl" and options.upstream == "pool" and modes is not None
        pool_tasks = build_tl_pool(target_id, modes, exclude_ids, config, options)
    for fold in range(options.n_folds):
        train_idx, test_idx = cv_split(canon_smiles, fold, n_splits, options.seed, options.split)
        rt_mean, rt_std = normalize_rt(canon_rt[train_idx])
        initialization_checkpoint_fold = initialization_checkpoint
        if pool_tasks is not None:
            vt = [i for i in train_idx if tgt_graphs[i] is not None]
            target_task = {"id": target_id, "ci": None, "cf": None,
                           "smiles": [canon_smiles[i] for i in vt], "graphs": [tgt_graphs[i] for i in vt],
                           "labels": torch.tensor((canon_rt[vt] - rt_mean) / (rt_std + 1e-8), dtype=torch.float32)}
            initialization_checkpoint_fold = initialization_checkpoint.replace(".pt", f"_{options.split}_s{options.seed}_fold{fold}.pt")
            pretrain_tl(target_id, modes, exclude_ids, config, options, device, initialization_checkpoint_fold,
                        tasks=pool_tasks, extra_tasks=[target_task])
        val_n = max(1, int(len(train_idx) * config.get("val_ratio", 0.1)))
        torch.manual_seed(options.seed + fold)
        perm = torch.randperm(len(train_idx)).numpy()
        inner_val, inner_train = train_idx[perm[:val_n]], train_idx[perm[val_n:]]
        if options.backbone in ("gin", "mpnn", "gat"):
            pack = lambda idx: [(tgt_graphs[i], float((canon_rt[i] - rt_mean) / (rt_std + 1e-8)))
                                for i in idx if tgt_graphs[i] is not None]
            model = make_model(config, options).to(device)
            if initialization_checkpoint_fold is not None:
                model.load_state_dict(torch.load(initialization_checkpoint_fold, map_location="cpu")["model"])
            y_true, y_pred, train_sec = gnn_finetune(
                model, pack(inner_train), pack(inner_val), pack(test_idx), device,
                lr=config.get("finetune_lr", 5e-5), epochs=options.finetune_epochs,
                patience=config.get("early_stopping_patience", 20), rt_mean=rt_mean, rt_std=rt_std,
                freeze_encoder=False, batch_size=config.get("batch_size", 64), verbose=options.verbose)
            infer_sec = 0.0
        else:
            mk = lambda idx: GraphormerRTDataset(canon_smiles, canon_rt, chrom_float, chrom_int,
                                                  rt_mean=rt_mean, rt_std=rt_std, indices=idx)
            bs = config.get("batch_size", 64)
            tl = DataLoader(mk(inner_train), batch_size=bs, shuffle=True, collate_fn=collate_fn)
            vl = DataLoader(mk(inner_val), batch_size=bs, shuffle=False, collate_fn=collate_fn)
            tel = DataLoader(mk(test_idx), batch_size=bs, shuffle=False, collate_fn=collate_fn)
            model = GraphormerRTWrapper(emb_dim=config["emb_dim"], n_heads=config["n_heads"],
                n_layers=config["n_encoder_layers"], n_mlp_layers=config["n_mlp_layers"],
                attn_dropout=config["attention_dropout"], dropout=config["dropout"]).to(device)
            if initialization_checkpoint_fold is not None:
                load_checkpoint(model, initialization_checkpoint_fold, strict=True)
            opt = torch.optim.Adam(model.parameters(), lr=config.get("finetune_lr", 5e-5))
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5, min_lr=1e-7)
            tmp = os.path.join(options.results_dir, f"tmp_{options.method_label}_{target_id}_f{fold}.pt")
            t0 = time.time()
            fit(model, tl, vl, opt, sched, device, max_epochs=options.finetune_epochs,
                patience=config.get("early_stopping_patience", 20), checkpoint_path=tmp,
                rt_mean=rt_mean, rt_std=rt_std, verbose=options.verbose)
            train_sec = time.time() - t0
            if os.path.exists(tmp):
                load_checkpoint(model, tmp, strict=True)
            t1 = time.time()
            y_true, y_pred, _ = eval_epoch(model, tel, device, rt_mean, rt_std)
            infer_sec = time.time() - t1
            if os.path.exists(tmp):
                os.remove(tmp)
        metrics = compute_metrics(y_true, y_pred)
        print(f"[integration] fold {fold+1}/{options.n_folds}: MAE={metrics['MAE']:.2f} MedAE={metrics['MedAE']:.2f} R2={metrics['R2']:.4f}")
        save_fold_result(options.results_dir, options.method_label, target_id, fold, metrics, train_sec, infer_sec)
    save_summary(options.results_dir, options.method_label, target_id)


def adapt_aligned_fold(target_id, fold, config, options, device, canon_smiles, canon_rt,
                       chrom_float, chrom_int, tgt_graphs, train_idx, test_idx,
                       rt_mean, rt_std, initialization_checkpoint, *, make_model):
    """Adapt one aligned fold's initialization to its target training data."""
    from torch.utils.data import DataLoader

    val_n = max(1, int(len(train_idx) * config.get("val_ratio", 0.1)))
    torch.manual_seed(options.seed + fold)
    perm = torch.randperm(len(train_idx)).numpy()
    inner_val, inner_train = train_idx[perm[:val_n]], train_idx[perm[val_n:]]
    if options.backbone in ("gin", "mpnn", "gat"):
        pack = lambda idx: [(tgt_graphs[i], float((canon_rt[i] - rt_mean) / (rt_std + 1e-8)))
                            for i in idx if tgt_graphs[i] is not None]
        model = make_model(config, options).to(device)
        model.load_state_dict(torch.load(initialization_checkpoint, map_location="cpu")["model"])
        enc_scale = 0.0 if options.finetune_freeze_encoder else options.finetune_encoder_lr_scale
        y_true, y_pred, train_sec = gnn_finetune(
            model, pack(inner_train), pack(inner_val), pack(test_idx), device,
            lr=config.get("finetune_lr", 5e-5), epochs=options.finetune_epochs,
            patience=config.get("early_stopping_patience", 20), rt_mean=rt_mean, rt_std=rt_std,
            freeze_encoder=(enc_scale <= 0.0), batch_size=config.get("batch_size", 64), verbose=options.verbose)
        infer_sec = 0.0
    else:
        mk = lambda idx: GraphormerRTDataset(canon_smiles, canon_rt, chrom_float, chrom_int,
                                              rt_mean=rt_mean, rt_std=rt_std, indices=idx)
        bs = config.get("batch_size", 64)
        train_loader = DataLoader(mk(inner_train), batch_size=bs, shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(mk(inner_val), batch_size=bs, shuffle=False, collate_fn=collate_fn)
        test_loader = DataLoader(mk(test_idx), batch_size=bs, shuffle=False, collate_fn=collate_fn)
        model = GraphormerRTWrapper(emb_dim=config["emb_dim"], n_heads=config["n_heads"],
            n_layers=config["n_encoder_layers"], n_mlp_layers=config["n_mlp_layers"],
            attn_dropout=config["attention_dropout"], dropout=config["dropout"]).to(device)
        load_checkpoint(model, initialization_checkpoint, strict=True)
        base_lr = config.get("finetune_lr", 5e-5)
        enc_scale = 0.0 if options.finetune_freeze_encoder else options.finetune_encoder_lr_scale
        is_enc = lambda n: n.startswith("graphormer.") and not n.startswith("graphormer.mlp.") and not n.startswith("graphormer.chrom_proj.")
        enc_p = [p for n, p in model.named_parameters() if is_enc(n)]
        rest_p = [p for n, p in model.named_parameters() if not is_enc(n)]
        if enc_scale <= 0.0:
            for p in enc_p:
                p.requires_grad_(False)
            opt = torch.optim.Adam(rest_p, lr=base_lr)
            print(f"[aligned] encoder frozen ({len(enc_p)} tensors); {len(rest_p)} head/cond trainable")
        else:
            opt = torch.optim.Adam([{"params": enc_p, "lr": base_lr * enc_scale},
                                    {"params": rest_p, "lr": base_lr}])
            print(f"[aligned] discriminative LR: encoder={base_lr*enc_scale:.2e}, head/cond={base_lr:.2e}")
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5, min_lr=1e-7)
        tmp = os.path.join(options.results_dir, f"tmp_{options.method_label}_{target_id}_f{fold}.pt")
        t0 = time.time()
        fit(model, train_loader, val_loader, opt, sched, device, max_epochs=options.finetune_epochs,
            patience=config.get("early_stopping_patience", 20), checkpoint_path=tmp,
            rt_mean=rt_mean, rt_std=rt_std, verbose=options.verbose)
        train_sec = time.time() - t0
        if os.path.exists(tmp):
            load_checkpoint(model, tmp, strict=True)
        t1 = time.time()
        y_true, y_pred, _ = eval_epoch(model, test_loader, device, rt_mean, rt_std)
        infer_sec = time.time() - t1
        if os.path.exists(tmp):
            os.remove(tmp)
    return compute_metrics(y_true, y_pred), train_sec, infer_sec

