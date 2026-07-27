#!/usr/bin/env python
"""Compare two notions of "near-duplicate upstream task" for each benchmark target:

  (1) RT criterion  — shares compounds (overlap >= 0.5) AND |Pearson RT corr| >= 0.7 on the shared
      compounds (the current pool_exclusion rule; the leak measure for the metadata-free GIN).
  (2) Metadata condition criterion — the two datasets were run under the *same LC condition*, judged
      from RepoRT metadata (column USP/dims/particle, temperature, flow, gradient %B start/end &
      duration, eluent additives). This is the leak measure that matters for the metadata-conditioned
      GRT (it conditions on these fields, so only same-condition overlap truly leaks).

For every target we list the pool datasets it shares compounds with, and show where the two criteria
AGREE (true replicate: same condition + correlated RT) vs DISAGREE (correlated RT but a genuinely
different condition — the datasets the RT rule over-excludes and the metadata rule would keep).

Run from repo root:  python scripts/compare_condition_metadata.py
"""
import os
import sys
import glob
import json

import numpy as np
import yaml
from scipy.stats import pearsonr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))                    # scripts/ for the helpers
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root for `timp`
from compute_pool_exclusion import load_dataset_rt, dataset_mode
from timp.models.chrom_encoder import load_dataset_metadata, load_gradient_profile

CONFIG = "scripts/config_timp.yaml"
OVERLAP_THRESH = 0.5
RTCORR_THRESH = 0.7
MIN_MOLS = 32


def key_condition(did, root):
    """A few interpretable LC-condition fields per dataset (for same-condition judgement)."""
    row = load_dataset_metadata(did, root)
    if row is None:
        return None
    g = load_gradient_profile(did, root)
    if g is not None and len(g) >= 2:
        start_b, end_b, dur = float(g[0, 1]), float(g[np.argmax(g[:, 0]), 1]), float(g[-1, 0])
        grad_max = float(g[:, 1].max())
    else:
        start_b = _f(row.get("gradient.start.B")); end_b = _f(row.get("gradient.end.B"))
        dur = np.nan; grad_max = max(start_b, end_b)
    return dict(
        usp=str(row.get("column.usp.code", "")).strip(),
        length=_f(row.get("column.length")), particle=_f(row.get("column.particle.size")),
        col_id=_f(row.get("column.id")), temp=_f(row.get("column.temperature")),
        flow=_f(row.get("column.flowrate")),
        start_b=start_b, grad_max=grad_max, dur=dur,
        col_name=str(row.get("column.name", "")).strip(),
    )


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return np.nan


def same_condition(a, b):
    """Heuristic 'same LC condition': same column chemistry + matching dims/temp/flow + similar
    gradient span & duration. Tolerances are generous (looking for genuine replicates)."""
    if a is None or b is None:
        return None, {}
    def close(x, y, tol):
        return (np.isnan(x) and np.isnan(y)) or (abs(x - y) <= tol)
    checks = {
        "usp": a["usp"] == b["usp"] and a["usp"] != "",
        "particle": close(a["particle"], b["particle"], 0.2),
        "length": close(a["length"], b["length"], 10),
        "col_id": close(a["col_id"], b["col_id"], 0.3),
        "temp": close(a["temp"], b["temp"], 5),
        "flow": close(a["flow"], b["flow"], 0.05),
        "grad_span": close(a["start_b"], b["start_b"], 10) and close(a["grad_max"], b["grad_max"], 10),
        "duration": close(a["dur"], b["dur"], 3),
    }
    return all(checks.values()), checks


def main():
    cfg = yaml.safe_load(open(CONFIG))
    root = cfg["repo_rt_root"]
    targets = list(cfg["hilic_targets"]) + list(cfg["rp_targets"])
    ids = sorted({f"report{os.path.basename(p).split('_')[0]}"
                  for p in glob.glob(os.path.join(root, "*", "*_rtdata_isomeric_success.tsv"))})
    rt = {i: load_dataset_rt(i, root) for i in ids}
    comp = {i: set(rt[i]) for i in ids}
    mode = {i: dataset_mode(i, root) for i in ids}
    elig = {i for i in ids if len(comp[i]) >= MIN_MOLS}
    cond = {i: key_condition(i, root) for i in set(targets) | elig}

    agree_excl = disagree_rtonly = disagree_condonly = 0
    for t in targets:
        rows = []
        for j in elig:
            if j == t or mode[j] != mode[t]:
                continue
            sh = set(rt[t]) & comp[j]
            ov = len(sh) / min(len(rt[t]), len(comp[j])) if sh else 0.0
            if ov < OVERLAP_THRESH:
                continue
            r = pearsonr([rt[t][s] for s in sh], [rt[j][s] for s in sh])[0] if len(sh) >= 5 else float("nan")
            rt_flag = (not np.isnan(r)) and abs(r) >= RTCORR_THRESH
            sc, checks = same_condition(cond[t], cond[j])
            rows.append((j, ov, r, rt_flag, sc, checks))
        if not rows:
            continue
        print(f"\n=== {t} ({mode[t]}) — {len(rows)} overlapping pool datasets ===")
        for j, ov, r, rt_flag, sc, checks in sorted(rows, key=lambda x: -abs(x[2] if x[2] == x[2] else 0)):
            tag = ("BOTH-exclude" if (rt_flag and sc) else
                   "RT-only (diff condition!)" if (rt_flag and not sc) else
                   "COND-only" if (sc and not rt_flag) else "neither")
            fails = [k for k, v in checks.items() if not v]
            print(f"  {j}: ov={ov:.2f} r={r:+.2f} rt_flag={int(rt_flag)} same_cond={int(bool(sc))}"
                  f"  -> {tag}" + (f"  (cond mismatch: {fails})" if rt_flag and not sc else ""))
            if rt_flag and sc:
                agree_excl += 1
            elif rt_flag and not sc:
                disagree_rtonly += 1
            elif sc and not rt_flag:
                disagree_condonly += 1
    print(f"\n=== SUMMARY over overlapping pairs ===")
    print(f"  RT-flag AND same-condition (true replicate; both agree exclude): {agree_excl}")
    print(f"  RT-flag but DIFFERENT condition (RT-rule over-excludes; GRT could keep): {disagree_rtonly}")
    print(f"  same-condition but NOT RT-flagged (RT-rule misses; rare):        {disagree_condonly}")


if __name__ == "__main__":
    main()
