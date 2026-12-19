#!/usr/bin/env python
"""Metadata removal (Table 3): Graphormer-RT + TL with the target's metadata present vs. removed
(every condition field set to its missing-field default), against metadata-free GIN + TIMPANI.

Needs baselines/results/stienstra2025{,_field100}_<t>.csv (run_baselines.sh,
run_experiments.sh metadata) and results_timp_benchmark_gin/. Run from the repository root:
    python notebook/analyze_metadata_removal.py
"""
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

T10 = ["report0027", "report0183", "report0185", "report0180", "report0262",
       "report0263", "report0264", "report0382", "report0401", "report0420"]
ARMS = {"present": "baselines/results/stienstra2025_{t}.csv",
        "removed": "baselines/results/stienstra2025_field100_{t}.csv",
        "GIN+TIMPANI": "results_timp_benchmark_gin/timp_gin_{t}.csv"}

r2 = pd.DataFrame({arm: [pd.read_csv(p.format(t=t)).R2.mean()
                         if os.path.exists(p.format(t=t)) else np.nan for t in T10]
                   for arm, p in ARMS.items()}, index=[t[6:] for t in T10])
print(r2.round(3).to_string())
print("\nmean R²: " + ", ".join(f"{a} {v:.3f}" for a, v in r2.mean().items()))
if r2.notna().all().all():
    loss = r2.present - r2.removed
    print(f"present vs. removed: Wilcoxon p = {wilcoxon(r2.present, r2.removed)[1]:.3f} (n = 10), "
          f"largest per-target loss {loss.max():.3f} (report{loss.idxmax()})")
    print(f"removed vs. GIN+TIMPANI: Wilcoxon p = {wilcoxon(r2.removed, r2['GIN+TIMPANI'])[1]:.3f}")
else:
    print("\nincomplete: " + ", ".join(f"{a} {n}" for a, n in r2.isna().sum().items() if n))
