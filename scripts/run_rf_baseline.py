#!/usr/bin/env python
"""Random-forest baseline (appendix): 300 trees on the full RDKit 2D descriptor set, missing values
imputed by the per-descriptor training-fold median. Same compounds as TIMPANI (run_timp.py's target
loader: void filter, canonical-SMILES deduplication) and the same 5-fold split, seed 42.

Run from the repository root:
    python scripts/run_rf_baseline.py [target ...]        # default: report0183 report0420
"""
import sys
import types

import numpy as np
import yaml
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from run_timp import _load_target  # noqa: E402
from timp.data.evaluate import compute_metrics  # noqa: E402
from timp.data.utils import cv_split  # noqa: E402

RDLogger.DisableLog("rdApp.*")
SEED, N_FOLDS = 42, 5


def descriptors(smiles):
    """Full RDKit 2D descriptor set; failed or infinite values become NaN."""
    rows = []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        row = []
        for _, fn in Descriptors.descList:
            try:
                row.append(float(fn(m)))
            except Exception:
                row.append(np.nan)
        rows.append(row)
    x = np.array(rows, dtype=np.float64)
    x[~np.isfinite(x)] = np.nan
    return x


def main(targets):
    cfg = yaml.safe_load(open("scripts/config_timp.yaml"))
    args = types.SimpleNamespace(data_dir="data/processed_graph")
    for t in targets:
        smiles, rt, _, _ = _load_target(t, cfg, args)
        x = descriptors(smiles)
        folds = []
        for fold in range(N_FOLDS):
            tr, te = cv_split(smiles, fold, N_FOLDS, SEED, "random")
            rf = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True),
                               RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1))
            rf.fit(x[tr], rt[tr])
            folds.append(compute_metrics(rt[te], rf.predict(x[te])))
        mean = {k: np.mean([f[k] for f in folds]) for k in folds[0]}
        print(f"{t}: {len(smiles)} compounds, " + ", ".join(f"{k} {v:.3f}" for k, v in mean.items()))


if __name__ == "__main__":
    main(sys.argv[1:] or ["report0183", "report0420"])
