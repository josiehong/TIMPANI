#!/usr/bin/env python
"""Pool-exclusion files for the revision experiments (scripts/run_revision.sh).

run_timp.py removes from a target's pool the benchmark targets in the config and
the datasets listed under the target's mode in ``--pool_exclusion``. This script
writes two kinds of exclusion file into results_revision/pool_files/:

* ``per-target``: for a target outside the benchmark, the matched-pool file plus
  the target and its same-condition replicates, so it never sits in its own pool.
* ``nearest``: for each k in 1, 3, 5, a file that keeps only the k pool datasets
  (same mode, >= 32 molecules) nearest to the target in LC condition, using the
  standardized metadata distance of Fig. 2e.

Run from the repository root (needs the RepoRT data):

    python scripts/make_pool_files.py per-target report0179 report0182 ...
    python scripts/make_pool_files.py nearest report0027 report0183 ...
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(_ROOT, "scripts"), os.path.join(_ROOT, "notebook")]
from compute_pool_exclusion import (CONFIG, MIN_MOLS, all_report_ids,  # noqa: E402
                                    dataset_mode, find_exclusions, load_dataset_rt)

BASE = "results_screen/pool_exclusion_mode.json"
OUT = "results_revision/pool_files"
KS = (1, 3, 5)


def _dump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def per_target(targets, cfg, base):
    """Matched-pool file extended with each target and its same-condition replicates."""
    benchmark = set(cfg.get("hilic_targets", [])) | set(cfg.get("rp_targets", []))
    targets = [t for t in targets if t not in benchmark]
    replicates, mode, _ = find_exclusions(targets, cfg["repo_rt_root"])
    _dump(replicates, f"{OUT}/replicates.json")
    for t in targets:
        out = {m: list(v) for m, v in base.items()}
        out[mode[t]] = sorted(set(base[mode[t]]) | {t} | set(replicates[t]))
        _dump(out, f"{OUT}/per_target/{t}.json")
        print(f"[pool] {t} ({mode[t]}): {len(out[mode[t]]) - len(base[mode[t]])} added")


def nearest(targets, cfg, base):
    """Files that keep only the k condition-nearest pool datasets of each target."""
    from analyze_pairwise_diag import condition_distances

    root = cfg["repo_rt_root"]
    benchmark = set(cfg.get("hilic_targets", [])) | set(cfg.get("rp_targets", []))
    ids = all_report_ids(root)
    size = {i: len(load_dataset_rt(i, root)) for i in ids}
    mode = {i: dataset_mode(i, root) for i in ids}
    dist = condition_distances(ids)
    rows = []
    for t in targets:
        m = mode[t]
        drop = set(base[m]) | benchmark | {t}
        pool = [i for i in ids if mode[i] == m and i not in drop and size[i] >= MIN_MOLS]
        pool.sort(key=lambda i: np.nan_to_num(dist(t, i), nan=np.inf))
        for k in KS:
            out = {M: list(base[M]) for M in ("RP", "HILIC")}
            out[m] = sorted(set(ids) - set(pool[:k]))
            _dump(out, f"{OUT}/nearest/{t}_top{k}.json")
        rows += [dict(target=t, rank=r + 1, source=i, cond_distance=dist(t, i),
                      source_size=size[i]) for r, i in enumerate(pool[:max(KS)])]
        print(f"[pool] {t} ({m}): {len(pool)} pool datasets, nearest "
              + ", ".join(f"{i[6:]} ({dist(t, i):.2f})" for i in pool[:max(KS)]))
    pd.DataFrame(rows).to_csv(f"{OUT}/nearest/sources.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=["per-target", "nearest"])
    ap.add_argument("targets", nargs="+")
    args = ap.parse_args()
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    with open(BASE) as f:
        base = json.load(f)
    (per_target if args.kind == "per-target" else nearest)(args.targets, cfg, base)


if __name__ == "__main__":
    main()
