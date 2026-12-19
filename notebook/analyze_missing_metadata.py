#!/usr/bin/env python
"""Metadata missingness (appendix table): the share of RepoRT datasets missing each of the eleven
chromatographic-condition fields that Graphormer-RT reads. A field is missing when its metadata
entry is empty (a recorded 0 counts as present). The gradient program is missing when
<id>_gradient.tsv is empty and the metadata has no gradient.start/end values either (the fallback
the model uses, e.g. for isocratic runs).

Run from the repository root:
    python notebook/analyze_missing_metadata.py
"""
import glob
import os

import pandas as pd

ROOT = "data/RepoRT/processed_data"
FIELDS = {
    "Temperature": ["column.temperature"],
    "Eluent B pH": ["eluent.B.pH"],
    "Eluent A pH": ["eluent.A.pH"],
    "Flow rate": ["column.flowrate"],
    "Column length": ["column.length"],
    "Column i.d.": ["column.id"],
    "Particle size": ["column.particle.size"],
    "Column manufacturer": ["column.name"],
    "USP code": ["column.usp.code"],
    "Dead time (t0)": ["column.t0"],
}
GRADIENT_COLS = ["gradient.start.B", "gradient.end.B"]


def empty(v):
    return pd.isna(v) or str(v).strip() == ""


rows = {}
for d in sorted(glob.glob(f"{ROOT}/[0-9][0-9][0-9][0-9]")):
    i = os.path.basename(d)
    meta = pd.read_csv(f"{d}/{i}_metadata.tsv", sep="\t", nrows=1).iloc[0]
    row = {f: any(empty(meta.get(c)) for c in cols) for f, cols in FIELDS.items()}
    grad = f"{d}/{i}_gradient.tsv"
    row["Gradient program"] = ((not os.path.exists(grad) or pd.read_csv(grad, sep="\t").empty)
                               and all(empty(meta.get(c)) for c in GRADIENT_COLS))
    rows[i] = row

df = pd.DataFrame.from_dict(rows, orient="index")
print(f"{len(df)} datasets\n")
print((100 * df.mean()).sort_values(ascending=False).round(1).to_string())
print(f"\nmissing at least one field: {100 * df.any(axis=1).mean():.1f}%")
print(f"missing at least one field other than temperature: "
      f"{100 * df.drop(columns='Temperature').any(axis=1).mean():.1f}%")
