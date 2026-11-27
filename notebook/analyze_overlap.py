#!/usr/bin/env python
"""Compound overlap between each target and its TIMPANI pool.

For each target: the fraction of its compounds that also occur in the pool under
another LC condition, and the fraction that occur there or have a close analog
(Morgan radius 2, 2048 bits, Tanimoto >= 0.7). The pool is rebuilt as run_timp.py
builds it: same-mode datasets with >= 32 molecules, minus the benchmark targets
and the target's exclusion file. The union of pool compounds is an upper bound on
exposure, since a run caps each pool dataset at --max_per_ds molecules.

Run from the repository root (needs the RepoRT data):

    python notebook/analyze_overlap.py [target ...]   # default: ten TL-difficult targets

Writes results_revision/overlap.csv and prints a markdown table.
"""
import json
import os
import sys

import pandas as pd
import yaml
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem

sys.path.insert(0, "scripts")
from compute_pool_exclusion import (CONFIG, MIN_MOLS, all_report_ids,  # noqa: E402
                                    dataset_mode, load_dataset_rt)

RDLogger.DisableLog("rdApp.*")
T10 = ["report0027", "report0183", "report0185", "report0180", "report0262",
       "report0263", "report0264", "report0382", "report0401", "report0420"]
BASE = "results_screen/pool_exclusion_mode.json"
PER_TARGET = "results_revision/pool_files/per_target/{t}.json"
_FP = {}


def fingerprint(smi):
    if smi not in _FP:
        mol = Chem.MolFromSmiles(smi)
        _FP[smi] = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048) if mol else None
    return _FP[smi]


def main(targets):
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    root = cfg["repo_rt_root"]
    benchmark = set(cfg.get("hilic_targets", [])) | set(cfg.get("rp_targets", []))
    ids = all_report_ids(root)
    comp = {i: set(load_dataset_rt(i, root)) for i in ids}
    mode = {i: dataset_mode(i, root) for i in ids}
    rows = []
    for t in targets:
        path = PER_TARGET.format(t=t)
        with open(path if os.path.exists(path) else BASE) as f:
            drop = set(json.load(f)[mode[t]]) | benchmark | {t}
        pool = [i for i in ids if mode[i] == mode[t] and i not in drop
                and len(comp[i]) >= MIN_MOLS]
        pool_cmpds = set().union(*(comp[i] for i in pool))
        analogs = [fp for fp in map(fingerprint, pool_cmpds - comp[t]) if fp is not None]
        tgt = [s for s in comp[t] if fingerprint(s) is not None]
        identical = sum(s in pool_cmpds for s in comp[t])
        close = sum(s in pool_cmpds or bool(analogs) and max(
            DataStructs.BulkTanimotoSimilarity(fingerprint(s), analogs)) >= 0.7 for s in tgt)
        rows.append(dict(target=t, mode=mode[t], n_compounds=len(comp[t]),
                         pool_datasets=len(pool), identical_frac=identical / len(comp[t]),
                         neighbor_or_identical_frac=close / len(tgt)))
        print(f"[overlap] {t}: identical {rows[-1]['identical_frac']:.1%}, "
              f"identical or analog {rows[-1]['neighbor_or_identical_frac']:.1%}", flush=True)
    df = pd.DataFrame(rows)
    os.makedirs("results_revision", exist_ok=True)
    df.to_csv("results_revision/overlap.csv", index=False)
    print("\n| Target | Mode | Compounds | Pool datasets | Identical | Identical or analog |")
    print("|---|---|---|---|---|---|")
    for r in df.itertuples():
        print(f"| {r.target[6:]} | {r.mode} | {r.n_compounds} | {r.pool_datasets} "
              f"| {r.identical_frac:.0%} | {r.neighbor_or_identical_frac:.0%} |")
    print(f"| Mean | | | | {df.identical_frac.mean():.0%} "
          f"| {df.neighbor_or_identical_frac.mean():.0%} |")


if __name__ == "__main__":
    main(sys.argv[1:] or T10)
