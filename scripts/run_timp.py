"""TIMPANI — driver (Stage 1 target-anchored meta-pretrain + Stage 2 frozen-encoder fine-tune).

Target-aware transfer: build a target-specific initialization from the target's own training fold
plus a pool of other tasks, then adapt (ANIL: freeze the meta-learned encoder). Backbone-agnostic
via ``--backbone`` — ``grt`` (Graphormer + chromatography metadata) or ``gin``/``mpnn``/``gat``
(metadata-free, pure-torch GNNs, no DGL).

Two stages, no SSL, no warmup, no SMRT:

  Stage 1  meta-pretrain a Graphormer-RT init over the RepoRT pool (each dataset = a task).
           Inner loop adapts the condition context ``z`` (= chrom node) + head on support;
           outer loop updates the shared encoder + head-base + ChromEncoder on query.
           The pool excludes ALL same-mode targets (identical to the GRT baseline pool), so
           the meta-init is target-agnostic and shared across a mode's targets — and never
           sees the target (leakage gate asserted).

  Stage 2  adapt to the target. Default recipe (``--align`` set): per-fold target-anchored
           Stage 1 + frozen-encoder (ANIL) fine-tune (``run_aligned``). Non-aligned path
           (``--align none``): full fine-tune of the shared meta-init (``stage2_full``).
           Self-contained — imports only the ``timp`` package, never ``baselines/``.
           ``--smoke`` runs a tiny TSV-based fine-tune locally (target NPZ not required).

Run from the repo root in the ``baselines`` env (needs RDKit + the installed ``timp`` pkg).

Examples:
    # local end-to-end smoke (few tasks, 1 fold, CPU)
    python scripts/run_timp.py -t report0183 --smoke --device -1 \
        --meta_steps 40 --k_support 8 --k_query 8 --max_per_ds 32 --max_tasks 4 --finetune_epochs 3

    # full run on the server (real GRT dims from config.yaml; Stage 2 == GRT baseline)
    python scripts/run_timp.py -t report0183 -s 42 --n_folds 5 --device 0
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent    # scripts/
_ROOT = _HERE.parent                        # repo root
sys.path.insert(0, str(_ROOT))              # so `import timp` resolves even without pip install -e .

import yaml

from timp.data.utils import (
    canonicalize_and_dedup,
    canonicalize_smiles,
    cv_split,
    determine_thr,
    drop_molecules,
    flat_smiles,
    load_smiles_and_rt,
    normalize_rt,
)
from timp.data.evaluate import compute_metrics, save_fold_result, save_summary
from timp.models.chrom_encoder import (
    TOTAL_FLOAT_DIM,
    TOTAL_INT_DIM,
    extract_chrom_features,
    get_chrom_features,
    load_dataset_metadata,
)
from timp.models.graphormer_features import smiles_to_graph_data
from timp.models.graphormer import Graphormer
from timp.models.gnn import GNN, gnn_finetune
from timp.models.gnn_features import EDGE_FEAT_DIM, NODE_FEAT_DIM, smiles_to_gnn_graph
from timp.trainer.timp_trainer import TimpTrainer


def _uses_metadata(args):
    return args.backbone == "grt"


def _featurize(smi, args):
    """Backbone-specific SMILES -> graph. GRT uses spatial-encoded dicts; GIN uses DGL-free
    node/edge-index dicts (metadata-free)."""
    return smiles_to_graph_data(smi) if args.backbone == "grt" else smiles_to_gnn_graph(smi)
from timp.data.grt_dataset import GraphormerRTDataset, build_pretrain_pool, collate_fn
from timp.models.grt_wrapper import GraphormerRTWrapper, eval_epoch, fit, load_checkpoint


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _mode_from_info(target_id, repo_rt_root):
    """Read a dataset's chromatography mode from its RepoRT ``*_info.tsv`` (method.type)."""
    import pandas as _pd
    num = target_id.replace("report", "")
    for p in glob.glob(os.path.join(repo_rt_root, "*", f"{num}_info.tsv")):
        try:
            return str(_pd.read_csv(p, sep="\t", nrows=1)["method.type"].iloc[0]).strip().lower()
        except Exception:
            return None
    return None


def mode_of(target_id, cfg):
    if target_id in set(cfg.get("hilic_targets", [])):
        return "hilic"
    if target_id in set(cfg.get("rp_targets", [])):
        return "rp"
    m = _mode_from_info(target_id, cfg.get("repo_rt_root", ""))   # fallback for un-configured datasets
    if m in ("hilic", "rp"):
        return m
    raise SystemExit(f"unknown mode for {target_id} (not in config and no info.tsv method.type)")


# --------------------------------------------------------------------------- Stage 1
def build_tasks(modes, exclude_ids, repo_rt_root, min_mols, max_per_ds, max_tasks, verbose, args=None):
    """Group the pool of one or more modes into per-dataset tasks: {graphs, labels(norm), ci, cf}.

    ``modes`` is a list, e.g. ``["hilic"]`` (mode-matched) or ``["hilic", "rp"]`` (cross-mode).
    Cross-mode is safe here because each task carries its own condition via ``z`` — RP and HILIC
    tasks coexist, distinguished by ``z``; per-task RT normalization handles the scale difference."""
    all_smiles, all_rt, labels, chrom_feats = [], [], [], {}
    for m in modes:
        s, r, cf_map, lab = build_pretrain_pool(m, exclude_ids, repo_rt_root, data_dir="", max_per_ds=max_per_ds)
        all_smiles += list(s); all_rt += list(r); labels += list(lab); chrom_feats.update(cf_map)
    by_task = defaultdict(lambda: {"smiles": [], "rt": []})
    for smi, rt, lab in zip(all_smiles, all_rt, labels):
        by_task[lab]["smiles"].append(smi)
        by_task[lab]["rt"].append(rt)

    use_meta = _uses_metadata(args) if args is not None else True
    tasks = []
    for did, d in by_task.items():
        graphs, rts, canon = [], [], []
        for smi, rt in zip(d["smiles"], d["rt"]):
            g = _featurize(smi, args) if args is not None else smiles_to_graph_data(smi)
            if g is not None:
                graphs.append(g)
                rts.append(rt)
                canon.append(canonicalize_smiles(str(smi)) or str(smi))
        if len(graphs) < min_mols:
            continue
        rt = np.asarray(rts, dtype=np.float32)
        mean, std = float(rt.mean()), float(rt.std() + 1e-8)
        cf, ci = chrom_feats.get(did, (np.zeros(TOTAL_FLOAT_DIM, np.float32), np.zeros(TOTAL_INT_DIM, np.float32)))
        tasks.append({
            "id": did,
            "smiles": canon,  # canonical SMILES per graph, for drop_molecules
            "graphs": graphs,
            "labels": torch.tensor((rt - mean) / std, dtype=torch.float32),
            # metadata-free backbones (GIN): no condition -> z0=None in the trainer
            "ci": torch.tensor(ci, dtype=torch.float32) if use_meta else None,
            "cf": torch.tensor(cf, dtype=torch.float32) if use_meta else None,
        })
        if max_tasks and len(tasks) >= max_tasks:
            break
    if verbose:
        print(f"[stage1] {len(tasks)} usable tasks (>= {min_mols} mols each)")
    return tasks


# Fixed GNN backbone architecture — single source of truth, intentionally NOT CLI-configurable
# so SC / TL / TIMPANI always share an identical backbone. GIN uses LayerNorm + mean readout.
GNN_ARCH = dict(
    emb_dim=300, num_layers=5, n_mlp_layers=2, dropout=0.1,
    readout="mean", heads=4,
)


def _make_model(cfg, args):
    if args.backbone in ("gin", "mpnn", "gat"):
        return GNN(
            node_in_feats=NODE_FEAT_DIM, edge_in_feats=EDGE_FEAT_DIM,
            backbone=args.backbone, **GNN_ARCH,
        )
    return Graphormer(
        emb_dim=cfg["emb_dim"], n_heads=cfg["n_heads"],
        n_layers=cfg["n_encoder_layers"], n_mlp_layers=cfg["n_mlp_layers"],
        attn_dropout=cfg["attention_dropout"], dropout=cfg["dropout"],
    )


def _make_trainer(model, device, args):
    return TimpTrainer(model, device, {
        "inner_lr": args.inner_lr, "meta_lr": args.meta_lr,
        "num_inner_steps": args.inner_steps, "second_order": args.second_order,
        "align": args.align, "align_alpha": args.align_alpha,
        "align_combine": args.align_combine, "align_ema": args.align_ema,
    })


def _sample_ep(d, ks, kq):
    """Sample a (support, query) episode from a task/target dict {graphs, labels, ci, cf}."""
    g, lab, n = d["graphs"], d["labels"], len(d["graphs"])
    idx = torch.randperm(n)[: ks + kq].tolist()
    sup = idx[:ks]
    qry = idx[ks:] if len(idx) > ks else sup
    if not qry:
        qry = sup
    return ([g[i] for i in sup], lab[sup], [g[i] for i in qry], lab[qry], d["ci"], d["cf"])


def _meta_loop(trainer, tasks, args, log_path, tgt_ref=None, model=None, src_w_accum=None):
    """Run args.meta_steps of meta-training. If ``tgt_ref`` is given (target train-fold data),
    each step is a **target-anchored weighted meta-batch**: the target contributes with weight 1
    and refreshes the alignment reference; ``align_meta_batch`` source tasks contribute weighted by
    gradient alignment; one optimizer step. Otherwise it's a uniform single-source step.

    Checkpoint selection: the default is ``--meta_select last`` (keep the final step). The opt-in
    ``--meta_select best`` (when ``model`` is passed) tracked a trailing-window mean of a leakage-free
    meta-query loss (FRESHLY sampled pool + target-train episodes, never the test fold) and restored
    the best snapshot; it was found to perform WORSE than last-step selection, so ``last`` is the
    method default and ``best`` is retained only for diagnostics."""
    ks, kq = args.k_support, args.k_query
    log_f = open(log_path, "w", newline="")
    log_w = csv.writer(log_f)
    log_w.writerow(["step", "elapsed_sec", "query_loss", "support_loss",
                    "a_mol", "a_cond", "w", "task"])
    print(f"[stage1] logging per-step loss → {log_path}")
    t0 = time.time()
    nan_streak = 0
    select_best = (getattr(args, "meta_select", "last") == "best") and model is not None
    interval = max(1, args.meta_steps // 20)          # eval/snapshot cadence + smoothing window
    warmup = int(getattr(args, "meta_warmup_frac", 0.25) * args.meta_steps)
    recent_q, best_val, best_state, best_step = [], float("inf"), None, -1
    for step in range(args.meta_steps):
        if tgt_ref is not None:
            tep = _sample_ep(tgt_ref, ks, kq)
            chosen = [random.choice(tasks) for _ in range(args.align_meta_batch)]
            seps = [_sample_ep(t, ks, kq) for t in chosen]
            if getattr(args, "meta_mode", "timpani") == "pool_support":
                # variant: sources' support -> inner adapt; target's query -> meta-gradient
                q = trainer.meta_step_pool_support([(sp[0], sp[1]) for sp in seps], (tep[2], tep[3]))
                qt = w = am = ac = float("nan"); s, tid = q, "poolsupport"
            else:
                qt, q, w, am, ac, ws_per = trainer.meta_batch_step(tep, seps)
                if src_w_accum is not None:            # opt-in: accumulate per-source alignment weights
                    for t, wi in zip(chosen, ws_per):
                        if wi == wi:                   # skip NaN (episode that failed backward)
                            src_w_accum.setdefault(t["id"], []).append(float(wi))
                s, tid = qt, "batch"   # log the target query loss in the 'support' column
        else:
            task = random.choice(tasks)
            n = len(task["graphs"])
            idx = torch.randperm(n)[: ks + kq].tolist()
            sup, qry = idx[:ks], idx[ks:]
            q, s, am, ac, w = trainer.meta_step(
                [task["graphs"][i] for i in sup], task["labels"][sup],
                [task["graphs"][i] for i in qry], task["labels"][qry],
                task["ci"], task["cf"],
            )
            tid = task["id"]
        log_w.writerow([step + 1, f"{time.time()-t0:.1f}", f"{q:.6f}", f"{s:.6f}",
                        f"{am:.4f}", f"{ac:.4f}", f"{w:.4f}", tid])
        nan_streak = nan_streak + 1 if not np.isfinite(q) else 0
        if nan_streak >= 50:
            log_f.close()
            raise SystemExit(f"[stage1] ABORT: query non-finite for {nan_streak} steps (see {log_path})")
        if select_best and np.isfinite(q):
            recent_q.append(q)
            if len(recent_q) > interval:
                recent_q.pop(0)
        if (step + 1) % interval == 0:
            log_f.flush()
            # best-checkpoint: snapshot when the smoothed (windowed) meta-query loss improves, post-warmup
            if select_best and step + 1 >= warmup and recent_q:
                wq = float(np.mean(recent_q))
                if wq < best_val:
                    best_val, best_step = wq, step + 1
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if args.verbose:
                extra = (f" tgt={s:.3f} a_mol={am:.2f} a_cond={ac:.2f} w={w:.2f}"
                         if tgt_ref is not None else "")
                print(f"[stage1 {step+1}/{args.meta_steps}] query={q:.4f}{extra} "
                      f"({time.time()-t0:.0f}s)", flush=True)
    log_f.close()
    if select_best and best_state is not None:
        model.load_state_dict(best_state)
        print(f"[stage1] restored best meta-init: step {best_step}/{args.meta_steps} "
              f"(smoothed query={best_val:.4f}); {'improved over' if best_step < args.meta_steps else 'kept'} final step", flush=True)


def stage1_meta_pretrain(target_id, modes, exclude_ids, cfg, args, device, meta_ckpt):
    tasks = build_tasks(
        modes, exclude_ids, cfg["repo_rt_root"],
        min_mols=args.k_support + args.k_query,
        max_per_ds=args.max_per_ds, max_tasks=args.max_tasks, verbose=True, args=args,
    )
    # LEAKAGE GATE: the target must never be a meta-training task.
    assert target_id not in {t["id"] for t in tasks}, f"LEAK: target {target_id} present in Stage-1 pool"
    if not tasks:
        raise SystemExit("[stage1] no usable tasks — lower --k_support/--k_query or check the pool")

    model = _make_model(cfg, args)
    trainer = _make_trainer(model, device, args)
    os.makedirs(os.path.dirname(meta_ckpt) or ".", exist_ok=True)
    _meta_loop(trainer, tasks, args, meta_ckpt.replace(".pt", "_loss.csv"), tgt_ref=None, model=model)
    torch.save({"model": model.state_dict()}, meta_ckpt)   # {"model": ...} → GRT load_checkpoint-compatible
    print(f"[stage1] saved meta-init → {meta_ckpt}")
    return model


# --------------------------------------------------------------------------- Stage 2
def _load_target_tsv(target_id, repo_rt_root):
    import pandas as pd
    numeric = target_id.replace("report", "")
    files = glob.glob(os.path.join(repo_rt_root, "*", f"{numeric}_rtdata_isomeric_success.tsv"))
    if not files:
        raise SystemExit(f"[stage2] no rtdata TSV for {target_id} under {repo_rt_root}")
    df = pd.read_csv(files[0], sep="\t")
    scol = "smiles.std" if "smiles.std" in df.columns else "smiles"
    rcol = "rt" if "rt" in df.columns else "RT"
    df = df[[scol, rcol]].dropna(); df.columns = ["smiles", "rt"]
    df["rt"] = pd.to_numeric(df["rt"], errors="coerce"); df = df.dropna(subset=["rt"])
    return df["smiles"].tolist(), df["rt"].values.astype(np.float32)


def stage2_smoke(target_id, cfg, args, device, meta_ckpt):
    """Tiny local fine-tune (1 fold) reading the target from its RepoRT TSV — proves the
    Stage-1→Stage-2 handoff (meta-init loads strict into the live GRT) and the fine-tune runs."""
    smiles, rt = _load_target_tsv(target_id, cfg["repo_rt_root"])
    canon_smiles, canon_rt, _ = canonicalize_and_dedup(smiles, rt)
    print(f"[stage2/smoke] target {target_id}: {len(canon_smiles)} compounds")

    chrom_float, chrom_int = get_chrom_features(target_id, cfg["repo_rt_root"])

    train_idx, test_idx = cv_split(canon_smiles, 0, max(2, args.n_folds), args.seed, args.split)
    rt_mean, rt_std = normalize_rt(canon_rt[train_idx])
    val_n = max(1, int(len(train_idx) * cfg.get("val_ratio", 0.1)))
    perm = torch.randperm(len(train_idx)).numpy()
    inner_val = train_idx[perm[:val_n]]; inner_train = train_idx[perm[val_n:]]

    mk = lambda idx: GraphormerRTDataset(canon_smiles, canon_rt, chrom_float, chrom_int, rt_mean, rt_std, indices=idx)
    from torch.utils.data import DataLoader
    bs = min(args.batch_size, len(inner_train))
    train_loader = DataLoader(mk(inner_train), batch_size=bs, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(mk(inner_val), batch_size=bs, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(mk(test_idx), batch_size=bs, shuffle=False, collate_fn=collate_fn)

    model = GraphormerRTWrapper(
        emb_dim=cfg["emb_dim"], n_heads=cfg["n_heads"],
        n_layers=cfg["n_encoder_layers"], n_mlp_layers=cfg["n_mlp_layers"],
        attn_dropout=cfg["attention_dropout"], dropout=cfg["dropout"],
    ).to(device)
    load_checkpoint(model, meta_ckpt, strict=True)   # meta-init drops straight in
    print("[stage2/smoke] loaded meta-init into live GRT (strict=True) ✓")

    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("finetune_lr", 5e-5))
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5, min_lr=1e-7)
    fold_ckpt = os.path.join(args.meta_dir, f"tmp_smoke_{target_id}.pt")
    fit(model, train_loader, val_loader, opt, sched, device,
        max_epochs=args.finetune_epochs, patience=args.finetune_epochs,
        checkpoint_path=fold_ckpt, rt_mean=rt_mean, rt_std=rt_std, verbose=args.verbose)
    load_checkpoint(model, fold_ckpt, strict=True)
    y_true, y_pred, _ = eval_epoch(model, test_loader, device, rt_mean, rt_std)
    os.path.exists(fold_ckpt) and os.remove(fold_ckpt)
    m = compute_metrics(y_true, y_pred)
    print(f"[stage2/smoke] fold0: MAE={m['MAE']:.2f} MedAE={m['MedAE']:.2f} R2={m['R2']:.4f}")
    return m


def _load_smrt_task(cfg, args):
    """Load METLIN-SMRT as a single upstream task ({graphs, labels(norm), ci, cf}), featurized with
    the same on-the-fly featurizer as the RepoRT pool. Requires ``smrt.csv`` (see preprocess_graph.py)."""
    import csv as _csv
    path = os.path.join(args.data_dir, "smrt.csv")
    if not os.path.exists(path):
        raise SystemExit(f"[tl] SMRT not found at {path}; enable SMRT in get_data.sh + preprocess_graph.py")
    graphs, rts = [], []
    with open(path) as f:
        for row in _csv.DictReader(f):
            g = _featurize(row["smiles"], args)
            if g is not None:
                graphs.append(g); rts.append(float(row["rt"]))
    rt = np.asarray(rts, dtype=np.float32)
    mean, std = float(rt.mean()), float(rt.std() + 1e-8)
    print(f"[tl] SMRT upstream: {len(graphs)} compounds")
    return {"id": "SMRT", "graphs": graphs,
            "labels": torch.tensor((rt - mean) / std, dtype=torch.float32), "ci": None, "cf": None}


def _load_single_repo_task(source_id, args):
    """Load one RepoRT dataset (by id) as a single upstream task, featurized like the pool. Used by
    the pairwise transfer diagnostic (``--upstream single``): pre-train from an arbitrary source
    dataset and fine-tune on the target, so transfer efficacy can be regressed on source->target
    chromatographic-condition distance vs. molecular overlap across many (source, target) pairs."""
    from timp.data.utils import canonicalize_and_dedup, determine_thr, load_smiles_and_rt
    path = os.path.join(args.data_dir, f"dataset_graph_{source_id}.npz")
    if not os.path.exists(path):
        raise SystemExit(f"[tl] single-source dataset not found at {path}")
    smiles, rt = load_smiles_and_rt(path)
    rt = np.asarray(rt, dtype=np.float32); thr = determine_thr(rt)   # void-filter, as in fine-tuning
    if thr > 0:
        keep = rt > thr; smiles = [s for s, k in zip(smiles, keep) if k]; rt = rt[keep]
    cs, crt, _ = canonicalize_and_dedup(smiles, rt)
    graphs, rts = [], []
    for s, r in zip(cs, crt):
        g = _featurize(s, args)
        if g is not None:
            graphs.append(g); rts.append(float(r))
    if len(graphs) < 8:
        raise SystemExit(f"[tl] single-source {source_id}: only {len(graphs)} usable compounds")
    a = np.asarray(rts, dtype=np.float32); mean, std = float(a.mean()), float(a.std() + 1e-8)
    print(f"[tl] single-source {source_id} upstream: {len(graphs)} compounds")
    return {"id": source_id, "graphs": graphs,
            "labels": torch.tensor((a - mean) / std, dtype=torch.float32), "ci": None, "cf": None}


def pretrain_tl(target_id, modes, exclude_ids, cfg, args, device, out_ckpt,
                tasks=None, extra_tasks=None):
    """Conventional transfer learning: standard supervised pre-training (per-task minibatches, fixed
    metadata context, no inner adaptation), saved as an init that Stage-2 fine-tunes on the target.
    ``--upstream smrt`` = single-source TL from METLIN-SMRT (the GIN baseline); ``--upstream pool`` =
    multi-source pre-training over the target-agnostic RepoRT pool; ``--upstream single`` = one RepoRT
    source dataset (--source_ds; pairwise diagnostic). The SMRT/single init is target-independent, so
    it is pre-trained once and reused across targets (skipped if the checkpoint already exists).

    ``tasks`` passes a prebuilt pool; ``extra_tasks`` (pooled ERM) are drawn instead of a pool task
    with probability ``args.pool_target_prob`` at each step."""
    if os.path.exists(out_ckpt):
        print(f"[tl] reusing existing pre-train init -> {out_ckpt}")
        return
    if tasks is not None:
        pass
    elif args.upstream == "smrt":
        tasks = [_load_smrt_task(cfg, args)]
    elif args.upstream == "single":
        assert args.source_ds, "--upstream single requires --source_ds"
        assert args.source_ds != target_id, f"[tl] source == target ({target_id}); no valid transfer"
        tasks = [_load_single_repo_task(args.source_ds, args)]
    else:
        tasks = _build_tl_pool(target_id, modes, exclude_ids, cfg, args)
        if not tasks:
            raise SystemExit("[tl] no usable pool tasks")
    model = _make_model(cfg, args).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("pretrain_lr", cfg.get("finetune_lr", 1e-4)))
    bs = args.k_support + args.k_query
    model.train()
    t0 = time.time()
    p_extra = args.pool_target_prob if extra_tasks else 0.0
    if extra_tasks:
        print(f"[tl] pooled ERM: target task drawn with probability {p_extra:.2f} per step")
    for step in range(args.meta_steps):
        if extra_tasks and random.random() < p_extra:
            task = random.choice(extra_tasks)
        else:
            task = random.choice(tasks)
        n = len(task["graphs"])
        idx = torch.randperm(n)[:bs].tolist()
        graphs = [task["graphs"][i] for i in idx]
        labels = task["labels"][idx].to(device)
        z = model.task_context(task["ci"].to(device), task["cf"].to(device)) if task["ci"] is not None else None
        preds = model.predict(graphs, z, device)
        loss = torch.nn.functional.huber_loss(preds, labels, delta=1.0)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if args.verbose and (step + 1) % max(1, args.meta_steps // 10) == 0:
            print(f"[tl-pretrain {step+1}/{args.meta_steps}] loss={loss.item():.4f} ({time.time()-t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(out_ckpt) or ".", exist_ok=True)
    torch.save({"model": model.state_dict()}, out_ckpt)
    print(f"[tl] saved conventional-pretrain init -> {out_ckpt}")


def _build_tl_pool(target_id, modes, exclude_ids, cfg, args):
    """Upstream pool for TL / pooled ERM; the target itself must never be in it."""
    tasks = build_tasks(modes, exclude_ids, cfg["repo_rt_root"], min_mols=args.pool_min_mols,
                        max_per_ds=args.max_per_ds, max_tasks=args.max_tasks, verbose=True,
                        args=args)
    assert target_id not in {t["id"] for t in tasks}, f"LEAK: target {target_id} in TL pool"
    return tasks


def stage2_full(target_id, cfg, args, device, meta_ckpt, modes=None, exclude_ids=None):
    """Non-aligned path: full 5-fold fine-tune of the (target-agnostic) meta-init into the target.
    Self-contained (no baseline import) — only the loaded init differs from scratch.

    With ``--pool_add_target_train`` (source-target pooled ERM) each fold first pre-trains on the
    pool plus that fold's target training data, then fine-tunes as usual."""
    from torch.utils.data import DataLoader
    canon_smiles, canon_rt, chrom_float, chrom_int = _load_target(target_id, cfg, args)
    tgt_graphs = [_featurize(s, args) for s in canon_smiles]
    os.makedirs(args.results_dir, exist_ok=True)
    n_splits = max(2, args.n_folds)
    pool_tasks = None
    if args.pool_add_target_train:
        assert args.strategy == "tl" and args.upstream == "pool" and modes is not None
        pool_tasks = _build_tl_pool(target_id, modes, exclude_ids, cfg, args)
    for fold in range(args.n_folds):
        train_idx, test_idx = cv_split(canon_smiles, fold, n_splits, args.seed, args.split)
        rt_mean, rt_std = normalize_rt(canon_rt[train_idx])
        meta_ckpt_fold = meta_ckpt
        if pool_tasks is not None:
            vt = [i for i in train_idx if tgt_graphs[i] is not None]
            target_task = {
                "id": target_id,
                "smiles": [canon_smiles[i] for i in vt],
                "graphs": [tgt_graphs[i] for i in vt],
                "labels": torch.tensor((canon_rt[vt] - rt_mean) / (rt_std + 1e-8),
                                       dtype=torch.float32),
                "ci": None,
                "cf": None,
            }
            # this init has seen the fold's training compounds, so it is only valid for
            # the same split scheme and fold seed: both go in the name, or a rerun with
            # another seed would reuse it and leak test compounds
            meta_ckpt_fold = meta_ckpt.replace(
                ".pt", f"_{args.split}_s{args.seed}_fold{fold}.pt")
            pretrain_tl(target_id, modes, exclude_ids, cfg, args, device, meta_ckpt_fold,
                        tasks=pool_tasks, extra_tasks=[target_task])
        val_n = max(1, int(len(train_idx) * cfg.get("val_ratio", 0.1)))
        torch.manual_seed(args.seed + fold)
        perm = torch.randperm(len(train_idx)).numpy()
        inner_val, inner_train = train_idx[perm[:val_n]], train_idx[perm[val_n:]]

        if args.backbone in ("gin", "mpnn", "gat"):
            pack = lambda idx: [(tgt_graphs[i], float((canon_rt[i] - rt_mean) / (rt_std + 1e-8)))
                                for i in idx if tgt_graphs[i] is not None]
            model = _make_model(cfg, args).to(device)
            if meta_ckpt_fold is not None:                  # None -> random init (scratch)
                model.load_state_dict(torch.load(meta_ckpt_fold, map_location="cpu")["model"])
            y_true, y_pred, train_sec = gnn_finetune(
                model, pack(inner_train), pack(inner_val), pack(test_idx), device,
                lr=cfg.get("finetune_lr", 5e-5), epochs=args.finetune_epochs,
                patience=cfg.get("early_stopping_patience", 20), rt_mean=rt_mean, rt_std=rt_std,
                freeze_encoder=False, batch_size=cfg.get("batch_size", 64), verbose=args.verbose)
            infer_sec = 0.0
        else:
            mk = lambda idx: GraphormerRTDataset(canon_smiles, canon_rt, chrom_float, chrom_int,
                                                 rt_mean=rt_mean, rt_std=rt_std, indices=idx)
            bs = cfg.get("batch_size", 64)
            tl = DataLoader(mk(inner_train), batch_size=bs, shuffle=True, collate_fn=collate_fn)
            vl = DataLoader(mk(inner_val), batch_size=bs, shuffle=False, collate_fn=collate_fn)
            tel = DataLoader(mk(test_idx), batch_size=bs, shuffle=False, collate_fn=collate_fn)
            model = GraphormerRTWrapper(
                emb_dim=cfg["emb_dim"], n_heads=cfg["n_heads"],
                n_layers=cfg["n_encoder_layers"], n_mlp_layers=cfg["n_mlp_layers"],
                attn_dropout=cfg["attention_dropout"], dropout=cfg["dropout"]).to(device)
            if meta_ckpt_fold is not None:                  # None -> random init (scratch)
                load_checkpoint(model, meta_ckpt_fold, strict=True)
            opt = torch.optim.Adam(model.parameters(), lr=cfg.get("finetune_lr", 5e-5))
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5, min_lr=1e-7)
            tmp = os.path.join(args.results_dir, f"tmp_{args.method_label}_{target_id}_f{fold}.pt")
            t0 = time.time()
            fit(model, tl, vl, opt, sched, device, max_epochs=args.finetune_epochs,
                patience=cfg.get("early_stopping_patience", 20), checkpoint_path=tmp,
                rt_mean=rt_mean, rt_std=rt_std, verbose=args.verbose)
            train_sec = time.time() - t0
            os.path.exists(tmp) and load_checkpoint(model, tmp, strict=True)
            t1 = time.time()
            y_true, y_pred, _ = eval_epoch(model, tel, device, rt_mean, rt_std)
            infer_sec = time.time() - t1
            os.path.exists(tmp) and os.remove(tmp)

        m = compute_metrics(y_true, y_pred)
        print(f"[stage2] fold {fold+1}/{args.n_folds}: MAE={m['MAE']:.2f} MedAE={m['MedAE']:.2f} R2={m['R2']:.4f}")
        save_fold_result(results_dir=args.results_dir, method=args.method_label, target_dataset=target_id,
                         fold=fold, metrics=m, train_sec=train_sec, infer_sec=infer_sec)
    save_summary(results_dir=args.results_dir, method=args.method_label, target_dataset=target_id)


# --------------------------------------------------------------------------- aligned (per-fold)
def _load_target(target_id, cfg, args):
    """Target compounds — NPZ if present (GRT-parity path), else the RepoRT TSV (smoke)."""
    npz = os.path.join(args.data_dir, f"dataset_graph_{target_id}.npz")
    if os.path.exists(npz):
        smiles, rt = load_smiles_and_rt(npz)
    else:
        smiles, rt = _load_target_tsv(target_id, cfg["repo_rt_root"])
    # Drop non-eluting (void-plateau) compounds — matches preprocess_graph.determine_thr, so targets
    # loaded without a pre-filtered NPZ (e.g. report0432/0435) are cleaned consistently. thr=0 (well-
    # separated datasets) is a strict no-op.
    rt = np.asarray(rt, dtype=np.float32)
    thr = determine_thr(rt)
    if thr > 0:
        keep = rt > thr
        n0 = len(rt)
        smiles = [s for s, k in zip(smiles, keep) if k]
        rt = rt[keep]
        print(f"[load] {target_id}: non-eluting filter rt>{thr:.2f} kept {len(rt)}/{n0}", flush=True)
    canon_smiles, canon_rt, _ = canonicalize_and_dedup(smiles, rt)
    cf, ci = get_chrom_features(target_id, cfg["repo_rt_root"])
    return canon_smiles, canon_rt, cf, ci


def _write_src_weights(results_dir, target_id, seed, accum, fold=None):
    """Write per-source mean gradient-alignment weight. fold=None -> aggregate over all folds;
    fold=<int> -> that fold only (file suffixed _fold<fold>)."""
    import csv as _csv
    os.makedirs(results_dir, exist_ok=True)
    tag = "" if fold is None else f"_fold{fold}"
    wpath = os.path.join(results_dir, f"srcweights_{target_id}_s{seed}{tag}.csv")
    with open(wpath, "w", newline="") as f:
        wr = _csv.writer(f); wr.writerow(["source", "mean_w", "std_w", "n_samples"])
        for sid, ws in sorted(accum.items(), key=lambda kv: -np.mean(kv[1])):
            wr.writerow([sid, f"{np.mean(ws):.6f}", f"{np.std(ws):.6f}", len(ws)])
    return wpath, len(accum)


def run_aligned(target_id, modes, exclude_ids, cfg, args, device):
    """Target-specific + per-fold: for each fold, meta-pretrain with gradient-alignment weighting
    against the target's TRAIN fold, then fine-tune that fold. Leakage-safe — the test fold never
    enters Stage 1. Writes per-fold results like the GRT baseline (method = args.method_label)."""
    from torch.utils.data import DataLoader

    tasks = build_tasks(modes, exclude_ids, cfg["repo_rt_root"],
                        min_mols=args.k_support + args.k_query,
                        max_per_ds=args.max_per_ds, max_tasks=args.max_tasks, verbose=True, args=args)
    assert target_id not in {t["id"] for t in tasks}, f"LEAK: target {target_id} in Stage-1 pool"
    if not tasks:
        raise SystemExit("[aligned] no usable source tasks")

    canon_smiles, canon_rt, chrom_float, chrom_int = _load_target(target_id, cfg, args)
    tgt_graphs = [_featurize(s, args) for s in canon_smiles]
    ci_t = torch.tensor(chrom_int, dtype=torch.float32) if _uses_metadata(args) else None
    cf_t = torch.tensor(chrom_float, dtype=torch.float32) if _uses_metadata(args) else None
    print(f"[aligned] target {target_id}: {len(canon_smiles)} compounds, align={args.align}")
    src_w_all = {} if getattr(args, "log_src_weights", False) else None   # opt-in per-source weight probe (aggregate)

    os.makedirs(args.results_dir, exist_ok=True)
    os.makedirs(args.meta_dir, exist_ok=True)
    n_splits = max(2, args.n_folds)

    for fold in range(args.n_folds):
        train_idx, test_idx = cv_split(canon_smiles, fold, n_splits, args.seed, args.split)
        if args.subsample_n and args.subsample_n < len(train_idx):
            # data-efficiency: keep only n train compounds (deterministic). Test fold is untouched,
            # so the reduced budget hits BOTH the Stage-1 target reference and Stage-2 fine-tune.
            sel = np.random.RandomState(args.seed + fold).permutation(len(train_idx))[:args.subsample_n]
            train_idx = train_idx[sel]
            print(f"[aligned] fold {fold}: subsampled train -> {len(train_idx)} compounds")
        rt_mean, rt_std = normalize_rt(canon_rt[train_idx])

        # --- Stage 1 (this fold): target reference = the train fold (valid graphs only) ---
        vt = [i for i in train_idx if tgt_graphs[i] is not None]
        tgt_ref = {
            "graphs": [tgt_graphs[i] for i in vt],
            "labels": torch.tensor((canon_rt[vt] - rt_mean) / (rt_std + 1e-8), dtype=torch.float32),
            "ci": ci_t, "cf": cf_t,
        }
        # --pool_exclude_test_mols: compound-disjoint pool for this fold, i.e. no test-fold
        # compound appears in any source task under any condition. Compounds are compared
        # as 2D SMILES, so a stereoisomer of a test compound is removed too.
        fold_tasks = tasks
        if args.pool_exclude_test_mols:
            test_set = {flat_smiles(canon_smiles[i]) for i in test_idx} - {None}
            fold_tasks, n_removed = drop_molecules(tasks, test_set,
                                                   args.k_support + args.k_query, key=flat_smiles)
            print(f"[aligned] fold {fold}: compound-disjoint pool, removed {n_removed} molecules "
                  f"matching {len(test_set)} test compounds; "
                  f"{len(fold_tasks)}/{len(tasks)} tasks remain", flush=True)
            assert not any(set(t["smiles"]) & test_set for t in fold_tasks), \
                "LEAK: test molecule left in pool"
        model = _make_model(cfg, args)
        trainer = _make_trainer(model, device, args)
        fold_ckpt = os.path.join(args.meta_dir, f"timp_align_{target_id}_{args.backbone}_s{args.seed}_fold{fold}.pt")
        # --no_target_anchor: target-agnostic Stage-1 (uniform pool meta-init, target excluded) —
        # ablation isolating P1 (target anchoring). Stage-2 (frozen, per-fold) stays identical.
        ref = None if args.no_target_anchor else tgt_ref
        src_w_fold = {} if src_w_all is not None else None
        _meta_loop(trainer, fold_tasks, args, fold_ckpt.replace(".pt", "_loss.csv"),
                   tgt_ref=ref, model=model,
                   src_w_accum=src_w_fold)
        if src_w_fold is not None:                         # write this fold's weights + merge into aggregate
            wp, ns = _write_src_weights(args.results_dir, target_id, args.seed, src_w_fold, fold=fold)
            print(f"[aligned] fold {fold}: wrote per-source weights -> {wp} ({ns} sources)")
            for sid, ws in src_w_fold.items():
                src_w_all.setdefault(sid, []).extend(ws)
        torch.save({"model": model.state_dict()}, fold_ckpt)

        # --- Stage 2 (this fold): fine-tune the fold-specific init (mirrors run_target) ---
        val_n = max(1, int(len(train_idx) * cfg.get("val_ratio", 0.1)))
        torch.manual_seed(args.seed + fold)
        perm = torch.randperm(len(train_idx)).numpy()
        inner_val, inner_train = train_idx[perm[:val_n]], train_idx[perm[val_n:]]
        if args.backbone in ("gin", "mpnn", "gat"):
            # metadata-free GNN: pure-torch fine-tune of the fold-specific init
            def _pack(idx):
                return [(tgt_graphs[i], float((canon_rt[i] - rt_mean) / (rt_std + 1e-8)))
                        for i in idx if tgt_graphs[i] is not None]
            gmodel = _make_model(cfg, args).to(device)
            gmodel.load_state_dict(torch.load(fold_ckpt, map_location="cpu")["model"])
            enc_scale = 0.0 if args.finetune_freeze_encoder else args.finetune_encoder_lr_scale
            y_true, y_pred, train_sec = gnn_finetune(
                gmodel, _pack(inner_train), _pack(inner_val), _pack(test_idx), device,
                lr=cfg.get("finetune_lr", 5e-5), epochs=args.finetune_epochs,
                patience=cfg.get("early_stopping_patience", 20), rt_mean=rt_mean, rt_std=rt_std,
                freeze_encoder=(enc_scale <= 0.0), batch_size=cfg.get("batch_size", 64),
                verbose=args.verbose)
            infer_sec = 0.0
        else:
            mk = lambda idx: GraphormerRTDataset(canon_smiles, canon_rt, chrom_float, chrom_int,
                                                 rt_mean=rt_mean, rt_std=rt_std, indices=idx)
            bs = cfg.get("batch_size", 64)
            train_loader = DataLoader(mk(inner_train), batch_size=bs, shuffle=True, collate_fn=collate_fn)
            val_loader = DataLoader(mk(inner_val), batch_size=bs, shuffle=False, collate_fn=collate_fn)
            test_loader = DataLoader(mk(test_idx), batch_size=bs, shuffle=False, collate_fn=collate_fn)

            gmodel = GraphormerRTWrapper(
                emb_dim=cfg["emb_dim"], n_heads=cfg["n_heads"],
                n_layers=cfg["n_encoder_layers"], n_mlp_layers=cfg["n_mlp_layers"],
                attn_dropout=cfg["attention_dropout"], dropout=cfg["dropout"]).to(device)
            load_checkpoint(gmodel, fold_ckpt, strict=True)
            # Discriminative Stage-2 fine-tuning: molecular encoder gets base_lr * enc_scale, the
            # head + condition pathway gets base_lr. enc_scale=0 -> frozen (ANIL); =1 -> full fine-tune.
            base_lr = cfg.get("finetune_lr", 5e-5)
            enc_scale = 0.0 if args.finetune_freeze_encoder else args.finetune_encoder_lr_scale

            def _is_enc(n):
                return (n.startswith("graphormer.") and not n.startswith("graphormer.mlp.")
                        and not n.startswith("graphormer.chrom_proj."))
            enc_p = [prm for n, prm in gmodel.named_parameters() if _is_enc(n)]
            rest_p = [prm for n, prm in gmodel.named_parameters() if not _is_enc(n)]
            if enc_scale <= 0.0:
                for prm in enc_p:
                    prm.requires_grad_(False)
                opt = torch.optim.Adam(rest_p, lr=base_lr)
                print(f"[aligned] encoder frozen ({len(enc_p)} tensors); {len(rest_p)} head/cond trainable")
            else:
                opt = torch.optim.Adam([{"params": enc_p, "lr": base_lr * enc_scale},
                                        {"params": rest_p, "lr": base_lr}])
                print(f"[aligned] discriminative LR: encoder={base_lr*enc_scale:.2e}, head/cond={base_lr:.2e}")
            sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, patience=10, factor=0.5, min_lr=1e-7)
            tmp = os.path.join(args.results_dir, f"tmp_{args.method_label}_{target_id}_f{fold}.pt")
            t0 = time.time()
            fit(gmodel, train_loader, val_loader, opt, sched, device,
                max_epochs=args.finetune_epochs, patience=cfg.get("early_stopping_patience", 20),
                checkpoint_path=tmp, rt_mean=rt_mean, rt_std=rt_std, verbose=args.verbose)
            train_sec = time.time() - t0
            if os.path.exists(tmp):
                load_checkpoint(gmodel, tmp, strict=True)
            t1 = time.time()
            y_true, y_pred, _ = eval_epoch(gmodel, test_loader, device, rt_mean, rt_std)
            infer_sec = time.time() - t1
            if os.path.exists(tmp):
                os.remove(tmp)
        m = compute_metrics(y_true, y_pred)
        print(f"[aligned] fold {fold+1}/{args.n_folds}: MAE={m['MAE']:.2f} MedAE={m['MedAE']:.2f} R2={m['R2']:.4f}")
        save_fold_result(results_dir=args.results_dir, method=args.method_label, target_dataset=target_id,
                         fold=fold, metrics=m, train_sec=train_sec, infer_sec=infer_sec)

    save_summary(results_dir=args.results_dir, method=args.method_label, target_dataset=target_id)
    if src_w_all is not None:                          # aggregate per-source weights over all folds
        wp, ns = _write_src_weights(args.results_dir, target_id, args.seed, src_w_all, fold=None)
        print(f"[aligned] wrote aggregate per-source alignment weights -> {wp} ({ns} sources)")
    print(f"[aligned] saved results for {target_id}")


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description="TIMPANI: target-aware transfer (Stage 1 + Stage 2)")
    p.add_argument("-t", "--target", required=True)
    p.add_argument("-s", "--seed", type=int, default=42)
    p.add_argument("--n_folds", type=int, default=5)
    p.add_argument("--device", type=int, default=0, help="-1 for CPU")
    p.add_argument("--config", default=str(_HERE / "config_timp.yaml"))
    p.add_argument("--pool_exclusion", default=None,
                   help="JSON {target: [near-dup ids]} — extra per-target pool exclusions "
                        "(near-duplicate datasets; see scripts/compute_pool_exclusion.py)")
    p.add_argument("--data_dir", default="data/processed_graph")
    p.add_argument("--results_dir", default="results_timp")
    p.add_argument("--method_label", default=None, help="default: timp_<backbone>")
    p.add_argument("--meta_dir", default="checkpoints_timp")
    p.add_argument("--smoke", action="store_true", help="tiny local end-to-end run (TSV-based Stage 2)")
    # Stage-1 meta hyperparams
    p.add_argument("--meta_steps", type=int, default=2000)
    p.add_argument("--meta_select", choices=["best", "last"], default="last",
                   help="Stage-1 meta-init checkpoint: 'last' (default) = keep the final step, the "
                        "behavior of all current results; 'best' = restore the step with the lowest "
                        "smoothed (windowed) meta-query loss after warmup (leakage-free; mirrors the "
                        "GRT+TL baseline's best-checkpoint load). Opt-in so existing runs stay reproducible.")
    p.add_argument("--meta_warmup_frac", type=float, default=0.25,
                   help="meta_select=best: ignore the first fraction of steps when picking the best init.")
    p.add_argument("--k_support", type=int, default=16)
    p.add_argument("--k_query", type=int, default=16)
    p.add_argument("--inner_lr", type=float, default=1e-3)   # cold-start (no warmup) diverges at 1e-2
    p.add_argument("--meta_lr", type=float, default=1e-4)
    p.add_argument("--inner_steps", type=int, default=5)
    p.add_argument("--second_order", action="store_true")
    p.add_argument("--max_per_ds", type=int, default=100)
    p.add_argument("--max_tasks", type=int, default=0, help="cap #pool tasks (0 = all)")
    p.add_argument("--pool_min_mols", type=int, default=1,
                   help="upstream=pool: min molecules per pool dataset; 32 (= k_support + "
                        "k_query) gives TIMPANI's exact pool")
    p.add_argument("--log_src_weights", action="store_true",
                   help="probe: write per-source mean gradient-alignment weight to results_dir/srcweights_<t>_s<seed>.csv")
    p.add_argument("--meta_mode", choices=["timpani", "pool_support"], default="timpani",
                   help="'timpani' (default): within-task support/query, target-anchored + alignment. "
                        "'pool_support' (variant): sources are the support set, target train fold is the "
                        "query; inner-adapt on sources, meta-gradient on the target. GIN (metadata-free) only.")
    # target-specific gradient-alignment weighting (per-fold Stage 1)
    p.add_argument("--align", choices=["none", "mol", "cond", "both"], default="none",
                   help="weight sources by gradient alignment with the target (per-fold Stage 1)")
    p.add_argument("--align_alpha", type=float, default=0.5, help="both: alpha*a_mol + (1-alpha)*a_cond")
    p.add_argument("--align_combine", choices=["sum", "prod"], default="sum")
    p.add_argument("--align_ema", type=float, default=0.9, help="EMA on the target reference gradient")
    p.add_argument("--align_meta_batch", type=int, default=4,
                   help="aligned path: #source tasks accumulated per step (target is always weight 1)")
    # backbone: grt (metadata, Graphormer) or gin (metadata-free, pure-torch GNN)
    # Backbone architecture is fixed: GNN -> GNN_ARCH constant, grt -> config_timp.yaml.
    p.add_argument("--backbone", choices=["grt", "gin", "mpnn", "gat"], default="grt")
    p.add_argument("--strategy", choices=["timpani", "tl", "scratch"], default="timpani",
                   help="timpani = target-anchored meta-init; tl = conventional pre-training; "
                        "scratch = train on the target only.")
    p.add_argument("--upstream", choices=["smrt", "pool", "single"], default=None,
                   help="TL upstream: 'smrt' = single-source METLIN-SMRT (conventional TL, GIN); "
                        "'pool' = RepoRT mode-pool; 'single' = one RepoRT source dataset given by "
                        "--source_ds (pairwise transfer diagnostic). Default: smrt for GNN, pool for grt.")
    p.add_argument("--source_ds", default=None,
                   help="upstream=single: RepoRT source id (e.g. report0186) to pre-train from.")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--finetune_epochs", type=int, default=150)
    p.add_argument("--finetune_lr", type=float, default=0.0, help="override cfg finetune_lr (0 = use cfg)")
    p.add_argument("--finetune_freeze_encoder", action="store_true",
                   help="Stage-2: freeze the molecular encoder, adapt only head + condition (ANIL-style)")
    p.add_argument("--finetune_encoder_lr_scale", type=float, default=1.0,
                   help="Stage-2 discriminative LR: encoder lr = finetune_lr * scale (0=frozen, 1=full)")
    p.add_argument("--subsample_n", type=int, default=0,
                   help="data-efficiency: cap the target TRAIN fold to N compounds (0 = full; test untouched)")
    p.add_argument("--pool_add_target_train", action="store_true",
                   help="tl/pool: source-target pooled ERM; pre-train per fold on the pool plus "
                        "the target's training fold, without meta-learning")
    p.add_argument("--pool_target_prob", type=float, default=0.2,
                   help="pooled ERM: probability of drawing the target per pre-training step "
                        "(0.2 matches one target gradient per four TIMPANI sources)")
    p.add_argument("--split", choices=["random", "scaffold"], default="random",
                   help="target CV split: random k-fold (paper) or Bemis-Murcko scaffold k-fold")
    p.add_argument("--pool_exclude_test_mols", action="store_true",
                   help="timpani: remove every test-fold molecule from all source tasks "
                        "(compound-disjoint pool)")
    p.add_argument("--no_target_anchor", action="store_true",
                   help="ablation (isolates P1): target-agnostic Stage-1 meta-init; keeps frozen Stage-2")
    p.add_argument("--verbose", action="store_true", default=True)
    args = p.parse_args()
    if args.upstream is None:                                 # conventional TL from SMRT (GNN) or pool (grt)
        args.upstream = "pool" if args.backbone == "grt" else "smrt"
    if args.method_label is None:
        _pfx = {"timpani": "timp", "tl": "tl", "scratch": "scratch"}[args.strategy]
        args.method_label = f"{_pfx}_{args.backbone}"

    with open(args.config) as f:
        cfg = yaml.safe_load(f)
    if args.finetune_lr:                     # override the fine-tune learning rate
        cfg["finetune_lr"] = args.finetune_lr
    set_seed(args.seed)
    device = torch.device(f"cuda:{args.device}" if (args.device >= 0 and torch.cuda.is_available()) else "cpu")
    print(f"device={device}  target={args.target}  smoke={args.smoke}")

    mode = mode_of(args.target, cfg)
    exclude = list(cfg.get("hilic_targets", [])) + list(cfg.get("rp_targets", []))  # exclude ALL targets (GRT parity)
    if args.pool_exclusion:                                   # matched shared pool: per-mode exclusion
        with open(args.pool_exclusion) as f:                  #   (all same-mode targets + union near-dups)
            emap = json.load(f)                               #   so TIMPANI + the GRT baseline share it.
        key = mode.upper()                                    # mode file keys: "RP" / "HILIC"
        near = emap.get(key, emap.get(args.target, []))       # fall back to a per-target file if given
        exclude = sorted(set(exclude) | set(near))
        print(f"[pool] pool_exclusion[{key}]: {len(near)} datasets excluded (matched pool); total excluded {len(exclude)}")
    modes, pool_tag = [mode], mode                      # mode-matched pool (GRT-parity; cross-mode transfer is prior work)
    if args.strategy in ("tl", "scratch"):
        # baselines on the SAME backbone/pool/fine-tune as TIMPANI (isolates target anchoring)
        print(f"\n=== {args.strategy.upper()} ({args.backbone}) pool={'+'.join(modes)} ===")
        ck = None
        if args.strategy == "tl":
            # SMRT init is target-independent (pre-train once, reuse); pool init excludes the target
            if args.upstream == "smrt":
                ck = os.path.join(args.meta_dir, "tl_init_smrt.pt")
            elif args.upstream == "single":
                ck = os.path.join(args.meta_dir, f"tl_init_single_{args.source_ds}_{args.backbone}.pt")
            else:
                ck = os.path.join(args.meta_dir, f"tl_init_pool_{pool_tag}_excl_{args.target}.pt")
            if not args.pool_add_target_train:
                pretrain_tl(args.target, modes, exclude, cfg, args, device, ck)
        stage2_full(args.target, cfg, args, device, ck, modes=modes, exclude_ids=exclude)
        print("\nDONE.")
        return

    if args.align != "none":
        # target-specific, per-fold: Stage 1 (aligned) + Stage 2 done together, per fold
        print(f"\n=== ALIGNED (per-fold, target-specific): align={args.align} "
              f"pool={'+'.join(modes)} excl. {len(exclude)} targets ===")
        run_aligned(args.target, modes, exclude, cfg, args, device)
        print("\nDONE.")
        return

    meta_ckpt = os.path.join(args.meta_dir, f"timp_init_{pool_tag}_{args.backbone}_s{args.seed}_excl_{args.target}.pt")
    print(f"\n=== STAGE 1: meta-pretrain ({'+'.join(modes)} pool, excl. {len(exclude)} targets) ===")
    stage1_meta_pretrain(args.target, modes, exclude, cfg, args, device, meta_ckpt)

    print("\n=== STAGE 2: fine-tune into live GRT ===")
    if args.smoke:
        stage2_smoke(args.target, cfg, args, device, meta_ckpt)
    else:
        stage2_full(args.target, cfg, args, device, meta_ckpt)
    print("\nDONE.")


if __name__ == "__main__":
    main()
