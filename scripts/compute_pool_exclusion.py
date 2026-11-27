#!/usr/bin/env python
"""Per-target pool exclusion for the TIMPANI benchmark.

We only exclude a pool dataset if it would let the target's held-out CV compounds be seen *as if
measured in the target's own condition* — i.e. a re-measurement (replicate) of the target. Using
public data measured under *different* conditions (even with correlated RT) is legitimate transfer,
not leakage, so it stays in the pool.

Two rules (choose with --rule):
  condition (default) — exclude same-mode datasets that share compounds (overlap >= OVERLAP_THRESH)
      AND were run under the SAME LC condition as the target (RepoRT metadata: column USP/dims/
      particle, temperature, flow, gradient span & duration). This is the principled rule for BOTH
      backbones: GRT conditions on the metadata, and the data-efficiency claim only forbids
      re-measuring the target's own assay.
  rt — exclude same-mode datasets with overlap >= OVERLAP_THRESH AND |Pearson RT corr| >= RTCORR_THRESH.
      Stricter (assumes structural-novelty generalization); use only for that secondary analysis.

Overlap = |A∩B| / min(|A|,|B|) on canonical 2D SMILES, over pool-eligible datasets (>= MIN_MOLS
compounds) of the same mode. Writes a per-target map and a per-mode matched-pool exclusion (all
same-mode targets + the union of their excluded datasets — what a single shared model must hold out).

Run from repo root:
    python scripts/compute_pool_exclusion.py                 # condition rule (default)
    python scripts/compute_pool_exclusion.py --rule rt       # RT-correlation rule (secondary analysis)
"""
import os
import sys
import glob
import json
import argparse

import numpy as np
import pandas as pd
import yaml
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # repo root for `timp`
from timp.models.chrom_encoder import load_dataset_metadata, load_gradient_profile

CONFIG = "scripts/config_timp.yaml"
OUT = "results_screen/pool_exclusion.json"
OUT_MODE = "results_screen/pool_exclusion_mode.json"   # per-mode exclusion for the shared matched pool
OVERLAP_THRESH = 0.5   # compound-overlap fraction: shares this fraction of the smaller dataset
RTCORR_THRESH = 0.7    # rt rule: retains them in the same order
MIN_SHARED = 5         # fewer shared compounds than this: can't test -> exclude (conservative)
MIN_MOLS = 32          # pool eligibility (TIMPANI task = k_support 16 + k_query 16)


def all_report_ids(root):
    ids = set()
    for p in glob.glob(os.path.join(root, "*", "*_rtdata_isomeric_success.tsv")):
        ids.add(f"report{os.path.basename(p).split('_')[0]}")
    return sorted(ids)


def _canon(smi):
    """Canonical 2D SMILES (strip atom maps, flatten stereo) — the GIN identity granularity."""
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)


def load_dataset_rt(dataset_id, root):
    """{canonical 2D SMILES: mean RT} from the dataset's rtdata TSV (averages duplicate readings)."""
    num = dataset_id.replace("report", "")
    files = glob.glob(os.path.join(root, "*", f"{num}_rtdata_isomeric_success.tsv"))
    if not files:
        return {}
    df = pd.read_csv(files[0], sep="\t")
    scol = "smiles.std" if "smiles.std" in df.columns else "smiles"
    rcol = "rt" if "rt" in df.columns else "RT"
    df = df[[scol, rcol]].dropna()
    tmp = {}
    for s, r in zip(df[scol], pd.to_numeric(df[rcol], errors="coerce")):
        if pd.isna(r):
            continue
        c = _canon(s)
        if c is not None:
            tmp.setdefault(c, []).append(float(r))
    return {k: float(np.mean(v)) for k, v in tmp.items()}


def dataset_mode(dataset_id, root):
    """RepoRT method.type ('RP' / 'HILIC' / ...) from the dataset's info.tsv."""
    num = dataset_id.replace("report", "")
    for p in glob.glob(os.path.join(root, "*", f"{num}_info.tsv")):
        try:
            return str(pd.read_csv(p, sep="\t", nrows=1)["method.type"].iloc[0]).strip().upper()
        except Exception:
            return "?"
    return "?"


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def key_condition(did, root):
    """Interpretable LC-condition fields for the same-condition judgement (None if no metadata)."""
    row = load_dataset_metadata(did, root)
    if row is None:
        return None
    g = load_gradient_profile(did, root)
    if g is not None and len(g) >= 2:
        start_b, grad_max, dur = float(g[0, 1]), float(g[:, 1].max()), float(g[-1, 0])
    else:
        start_b, end_b = _f(row.get("gradient.start.B")), _f(row.get("gradient.end.B"))
        vals = [v for v in (start_b, end_b) if not np.isnan(v)]
        grad_max = max(vals) if vals else np.nan; dur = np.nan
    return dict(
        usp=str(row.get("column.usp.code", "")).strip(),
        length=_f(row.get("column.length")), particle=_f(row.get("column.particle.size")),
        col_id=_f(row.get("column.id")), temp=_f(row.get("column.temperature")),
        flow=_f(row.get("column.flowrate")), start_b=start_b, grad_max=grad_max, dur=dur,
    )


def same_condition(a, b):
    """True if datasets a, b were (heuristically) run under the SAME LC condition."""
    if a is None or b is None:
        return False
    def close(x, y, tol):
        return (np.isnan(x) and np.isnan(y)) or (abs(x - y) <= tol)
    return (
        a["usp"] == b["usp"] and a["usp"] != ""
        and close(a["particle"], b["particle"], 0.2)
        and close(a["length"], b["length"], 10)
        and close(a["col_id"], b["col_id"], 0.3)
        and close(a["temp"], b["temp"], 5)
        and close(a["flow"], b["flow"], 0.05)
        and close(a["start_b"], b["start_b"], 10) and close(a["grad_max"], b["grad_max"], 10)
        and close(a["dur"], b["dur"], 3)
    )


def find_exclusions(targets, root, rule="condition", min_mols=MIN_MOLS):
    """Same-mode pool datasets to exclude for each target under ``rule``.

    Returns:
        (excl, mode, comp): {target: sorted excluded ids}, {id: mode} and
        {id: set of canonical SMILES} for every RepoRT dataset.
    """
    ids = all_report_ids(root)
    print(f"[excl] {len(ids)} RepoRT datasets under {root}; rule={rule}; min_mols={min_mols}")
    rt = {i: load_dataset_rt(i, root) for i in ids}
    comp = {i: set(rt[i]) for i in ids}
    mode = {i: dataset_mode(i, root) for i in ids}
    eligible = {i for i in ids if len(comp[i]) >= min_mols}
    cond = {}
    if rule == "condition":
        cond = {i: key_condition(i, root) for i in eligible | set(targets)}
    print(f"[excl] pool-eligible (>= {min_mols} mols): "
          f"RP {sum(mode[i] == 'RP' for i in eligible)}, "
          f"HILIC {sum(mode[i] == 'HILIC' for i in eligible)}")

    out = {}
    for t in targets:
        rt_t = rt.get(t, {})
        if not rt_t:
            print(f"[excl] {t}: no RepoRT TSV, empty exclusion")
            out[t] = []
            continue
        excl = []
        for j in eligible:
            if j == t or mode[j] != mode[t]:
                continue
            shared = set(rt_t) & comp[j]
            if not shared or len(shared) / min(len(rt_t), len(comp[j])) < OVERLAP_THRESH:
                continue
            if rule == "condition":
                if same_condition(cond.get(t), cond.get(j)):
                    excl.append(j)
            elif len(shared) < MIN_SHARED:
                excl.append(j)
            else:
                r = pearsonr([rt_t[s] for s in shared], [rt[j][s] for s in shared])[0]
                if abs(r) >= RTCORR_THRESH:
                    excl.append(j)
        out[t] = sorted(excl)
        print(f"[excl] {t} ({mode[t]}, {len(rt_t)} mols): {len(excl)} excluded {out[t]}")
    return out, mode, comp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", choices=["condition", "rt"], default="condition")
    ap.add_argument("--min_mols", type=int, default=MIN_MOLS,
                    help="pool eligibility = k_support + k_query")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--out_mode", default=OUT_MODE)
    ap.add_argument("targets", nargs="*")
    args = ap.parse_args()
    min_mols = args.min_mols

    cfg = yaml.safe_load(open(CONFIG))
    root = cfg["repo_rt_root"]
    targets = args.targets or sorted(set(cfg.get("hilic_targets", []))
                                     | set(cfg.get("rp_targets", [])))
    out, mode, comp = find_exclusions(targets, root, args.rule, min_mols)
    ids = list(comp)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"[excl] wrote {args.out} ({len(out)} targets)")

    # per-mode exclusion for the shared matched pool (all same-mode targets + union of their exclusions)
    mode_excl = {}
    for m in ("RP", "HILIC"):
        m_targets = [t for t in targets if mode.get(t) == m]
        union = set(m_targets)
        for t in m_targets:
            union |= set(out[t])
        mode_excl[m] = sorted(union)
        tasks = sum(mode[i] == m and i not in union and len(comp[i]) >= min_mols for i in ids)
        print(f"[excl] {m} matched pool: exclude {len(union)} ({len(m_targets)} targets + union) "
              f"-> {tasks} TIMPANI tasks (>= {min_mols} mols)")
    os.makedirs(os.path.dirname(args.out_mode) or ".", exist_ok=True)
    json.dump(mode_excl, open(args.out_mode, "w"), indent=1)
    print(f"[excl] wrote {args.out_mode} (RP={len(mode_excl['RP'])}, HILIC={len(mode_excl['HILIC'])})")


if __name__ == "__main__":
    main()
