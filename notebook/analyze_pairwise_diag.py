#!/usr/bin/env python
"""Analyze the PAIRWISE transfer diagnostic (scripts/run_pairwise_diag.sh output).

For every (source -> target) single-source-TL pair we have the fine-tuned transfer R^2.
We regress that transfer quality on two source->target pair properties:
  * condition distance -- standardized LC-metadata distance (column chem/dims, flow, gradient)
                          + mode & USP mismatch penalties (same metric family as fig:motivation b).
  * molecular overlap  -- fraction of TARGET compounds covered (max Tanimoto >= 0.7) by the SOURCE.

The key strengthening over the single-source (SMRT-only) diagnostic: we CENTER within each
target (subtract that target's mean transfer R^2), so the correlation is WITHIN-target -- it
controls for target difficulty and shows that, for the same target, closer-condition sources
transfer better while molecular overlap does not explain it. This removes the "it's just SMRT"
objection and multiplies the sample size (pairs, not targets).

Inputs : results_pairwise_diag/diag_<source>_<target>.csv (per-fold), RepoRT metadata + TSVs.
Output : doc/latex/figure/pairwise_diag_{condition,molecular}.pdf (+ .png); prints stats table.
         Per-dataset fingerprints cached to results_pairwise_diag/_fp_cache.npz.
Run    : python notebook/analyze_pairwise_diag.py     (from repo root)
"""
import os, sys, glob, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, yaml
from scipy.stats import pearsonr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
sys.path.insert(0, "scripts")
from compare_condition_metadata import key_condition
from compute_pool_exclusion import dataset_mode
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")

RES = "results_pairwise_diag"
OUT = "doc/latex/figure"
ROOT = yaml.safe_load(open("scripts/config_timp.yaml"))["repo_rt_root"]
FPC = os.path.join(RES, "_fp_cache.npz")
NUM = ["length", "particle", "col_id", "flow", "start_b", "grad_max", "dur"]
TANI = 0.7


def load_pairs():
    """(source, target) -> mean transfer R^2, MedAE over folds."""
    rows = []
    for f in glob.glob(os.path.join(RES, "diag_report*_report*.csv")):
        base = os.path.basename(f)[:-4]                     # diag_<source>_<target>
        parts = base.split("_")
        if len(parts) != 3:
            continue
        _, src, tgt = parts
        df = pd.read_csv(f)
        if "R2" not in df.columns or len(df) < 3:
            continue
        rows.append((src, tgt, float(df["R2"].mean()), float(df["MedAE"].mean())))
    return pd.DataFrame(rows, columns=["source", "target", "R2", "MedAE"])


def condition_distances(ids):
    """Pairwise standardized LC-condition distance + mode/USP penalties (as in fig:motivation)."""
    feats = {i: key_condition(i, ROOT) for i in ids}
    feats = {i: c for i, c in feats.items() if c}
    ids = sorted(feats)
    X = np.array([[feats[i].get(k, np.nan) for k in NUM] for i in ids], float)
    med = np.nanmedian(X, axis=0)
    X = np.where(np.isnan(X), med, X)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    zi = {i: Z[k] for k, i in enumerate(ids)}
    usp = {i: feats[i].get("usp", "") for i in ids}
    mode = {i: dataset_mode(i, ROOT) for i in ids}
    def dist(a, b):
        if a not in zi or b not in zi:
            return np.nan
        return float(np.linalg.norm(zi[a] - zi[b])
                     + (2.0 if mode[a] != mode[b] else 0.0)
                     + (1.0 if usp[a] != usp[b] else 0.0))
    return dist


def _smiles(did):
    i = did.replace("report", "")
    g = glob.glob(os.path.join(ROOT, "*", f"{i}_rtdata_canonical_success.tsv"))
    if not g:
        return []
    df = pd.read_csv(g[0], sep="\t")
    col = "smiles.std" if "smiles.std" in df.columns else "smiles"
    return [str(s) for s in df[col].dropna().unique()]


def fingerprints(ids):
    if os.path.exists(FPC):
        d = np.load(FPC, allow_pickle=True)
        return {k: list(v) for k, v in d["fp"].item().items()}
    fp = lambda s: (lambda m: AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m else None)(Chem.MolFromSmiles(s))
    cache = {}
    for i in ids:
        print(f"[pairwise] fingerprints {i} ...", flush=True)
        cache[i] = [x for x in (fp(s) for s in _smiles(i)) if x is not None]
    np.savez(FPC, fp=np.array(cache, dtype=object))   # bit vectors pickle fine
    return cache


def molecular_overlap(src, tgt, fps):
    """Fraction of TARGET compounds with a source neighbour at Tanimoto >= TANI."""
    S, T = fps.get(src, []), fps.get(tgt, [])
    if not S or not T:
        return np.nan
    return float(np.mean([max(DataStructs.BulkTanimotoSimilarity(q, S)) >= TANI for q in T]))


def _fmt_p(p):
    """LaTeX scientific notation for a p-value, e.g. 2.4e-24 -> '2.4{\\times}10^{-24}'."""
    import math
    if not (p > 0):
        return "0"
    e = int(math.floor(math.log10(p)))
    m = p / 10 ** e
    return f"{m:.1f}{{\\times}}10^{{{e}}}"


def _panel(x, y, xlabel, name):
    """Within-target partial scatter (both axes centered per target). Paper palette:
    cornflowerblue points + tomato fit line, matching fig:motivation; style/size unchanged."""
    fig, ax = plt.subplots(figsize=(2.24, 2.24))          # same size as motiv panels (a,b,c)
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    ax.scatter(x, y, s=9, alpha=0.45, color="cornflowerblue", edgecolor="none")
    r, p = pearsonr(x, y)
    b, a = np.polyfit(x, y, 1)
    xs = np.linspace(x.min(), x.max(), 50)
    ax.plot(xs, a + b * xs, "k", lw=1.0)          # black fit line, same as motiv panels (b,c)
    ax.axhline(0, color="0.8", lw=0.4, zorder=0); ax.axvline(0, color="0.8", lw=0.4, zorder=0)
    ax.set_xlabel(xlabel); ax.set_ylabel("Transfer-learning $R^2$\n(target-centered)")
    # no title (subfigure labels added in LaTeX); r, p, n annotation at font 6, matching a,b,c
    hx, ha_ = (0.96, "right") if r < 0 else (0.04, "left")   # neg slope -> top-right free; pos -> top-left
    ax.text(hx, 0.95, f"$r={r:.2f}$\n$p={_fmt_p(p)}$\n$n={len(x)}$",
            transform=ax.transAxes, ha=ha_, va="top", fontsize=7, linespacing=1.4)
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{OUT}/{name}.png", dpi=150, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return r, p, len(x)


def main():
    os.makedirs(OUT, exist_ok=True)
    pairs = load_pairs()
    if pairs.empty:
        raise SystemExit(f"[pairwise] no results in {RES}/ -- run scripts/run_pairwise_diag.sh first")
    ids = sorted(set(pairs.source) | set(pairs.target))
    dist = condition_distances(ids)
    fps = fingerprints(ids)
    pairs["cdist"] = [dist(s, t) for s, t in zip(pairs.source, pairs.target)]
    pairs["overlap"] = [molecular_overlap(s, t, fps) for s, t in zip(pairs.source, pairs.target)]
    # within-target centering: subtract each target's mean from BOTH outcome and predictors, so the
    # reported correlation is the true within-target association (controls for target difficulty).
    for c in ("R2", "cdist", "overlap"):
        pairs[c + "c"] = pairs[c] - pairs.groupby("target")[c].transform("mean")

    rc, pc, nc = _panel(pairs.cdistc.values, pairs.R2c.values,
                        "Condition distance\n(target-centered)", "pairwise_diag_condition")
    rm, pm, nm = _panel(pairs.overlapc.values, pairs.R2c.values,
                        "Molecular overlap\n(target-centered)", "pairwise_diag_molecular")
    print("\n===== PAIRWISE TRANSFER DIAGNOSTIC =====")
    print(f"pairs: {len(pairs)}  targets: {pairs.target.nunique()}  sources: {pairs.source.nunique()}")
    print(f"within-target  condition-distance  vs transfer R2 : r={rc:+.3f}  p={pc:.2e}  (n={nc})")
    print(f"within-target  molecular-overlap   vs transfer R2 : r={rm:+.3f}  p={pm:.2e}  (n={nm})")
    print("per-target correlations (condition-distance | molecular-overlap):")
    for t, g in pairs.groupby("target"):
        okc = np.isfinite(g.cdist) & np.isfinite(g.R2)
        oko = np.isfinite(g.overlap) & np.isfinite(g.R2)
        rcc = pearsonr(g.cdist[okc], g.R2[okc])[0] if okc.sum() >= 4 else float("nan")
        rmm = pearsonr(g.overlap[oko], g.R2[oko])[0] if oko.sum() >= 4 else float("nan")
        print(f"   {t}: condition r={rcc:+.3f} | overlap r={rmm:+.3f}")
    pairs.to_csv(os.path.join(RES, "pairwise_summary.csv"), index=False)
    print(f"\nwrote {RES}/pairwise_summary.csv and {OUT}/pairwise_diag_*.pdf")


if __name__ == "__main__":
    main()
