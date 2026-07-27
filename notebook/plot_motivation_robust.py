#!/usr/bin/env python
"""Motivation figure (fig:motivation) --- 3 subfigures, robust (overlap-free) version.

Regenerates from the current (rerun) GIN screen + RepoRT LC metadata:
  (a) motiv_sc_vs_tl.pdf  -- TL vs from-scratch R2 per dataset; TL-difficult (TL<0.8) red;
                            HILIC (cross-mode) targets outlined.
  (b) motiv_condition.pdf -- TL R2 vs chromatographic-condition DISTANCE to the SMRT source,
                            from LC metadata (column chemistry, gradient, eluent, flow). r~=-0.68.
  (c) motiv_molecular.pdf -- TL R2 vs molecular COVERAGE by SMRT (frac. Tanimoto >= 0.7). ~flat.

SMRT = METLIN-SMRT = RepoRT dataset 0186 (80,038 compounds); its LC metadata gives an
overlap-free condition distance, so panel (b) is defined for every dataset (incl. HILIC).

Inputs : results_screen_rerun/summary.csv (SC/TL), data/processed_graph/smrt.csv, RepoRT metadata+TSVs.
Output : doc/latex/figure/motiv_{sc_vs_tl,condition,molecular}.pdf (+ .png).
         Molecular coverage is cached to results_screen_rerun/coverage.csv (slow to recompute).
Run    : python notebook/plot_motivation_robust.py   (from repo root)
"""
import os, sys, csv, glob, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, yaml
from scipy.stats import pearsonr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({   # shared figure style (matches Figs 1, 3, 4, 5)
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})
from matplotlib.lines import Line2D
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit import RDLogger; RDLogger.DisableLog("rdApp.*")

sys.path.insert(0, "scripts")
from compare_condition_metadata import key_condition
from compute_pool_exclusion import dataset_mode

SCREEN = "results_screen_rerun"
SMRT_ID = "report0186"                 # METLIN-SMRT as a RepoRT dataset
SMRT_CSV = "data/processed_graph/smrt.csv"
OUT = "doc/latex/figure"
COVCACHE = os.path.join(SCREEN, "coverage.csv")
ROOT = yaml.safe_load(open("scripts/config_timp.yaml"))["repo_rt_root"]
BLUE, RED, THR = "cornflowerblue", "tomato", 0.8
NUM = ["length", "particle", "col_id", "flow", "start_b", "grad_max", "dur"]
DROP = {"0184", "0383"}          # near-duplicates collapsed at benchmark selection (0184->0183, 0383->0382)
ROBUST_TL = {"0262": 0.78}       # 0262 straddles 0.8 on GPU noise (single draw 0.80); multi-seed mean 0.78 -> TL-difficult


def load_scores():
    sc, tl = {}, {}
    for r in csv.reader(open(os.path.join(SCREEN, "summary.csv"))):
        if not r: continue
        if r[0] == "scratch_gin": sc[r[1].replace("report", "")] = float(r[6])
        elif r[0] == "tl_gin":    tl[r[1].replace("report", "")] = float(r[6])
    return sc, tl


def condition_distance(ids):
    """Standardized numeric LC-metadata distance to SMRT + mode/column mismatches."""
    def feat(did):
        c = key_condition(did, ROOT)
        return ([c.get(k, np.nan) for k in NUM], c.get("usp", ""), dataset_mode(did, ROOT)) if c else None
    ref = feat(SMRT_ID)
    rows = [(i, *feat(f"report{i}")) for i in ids if feat(f"report{i}")]
    X = np.array([r[1] for r in rows], float)
    med = np.nanmedian(np.vstack([X, ref[0]]), axis=0)
    imp = lambda v: [med[j] if np.isnan(x) else x for j, x in enumerate(v)]
    Xi = np.array([imp(r[1]) for r in rows]); refi = np.array(imp(ref[0]))
    mu, sd = Xi.mean(0), Xi.std(0) + 1e-9
    Xs, refs = (Xi - mu) / sd, (refi - mu) / sd
    dist = {}
    for k, (i, _, usp, mode) in enumerate(rows):
        dist[i] = float(np.linalg.norm(Xs[k] - refs)
                        + (2.0 if mode != ref[2] else 0.0) + (1.0 if usp != ref[1] else 0.0))
    return dist


def molecular_coverage(ids):
    if os.path.exists(COVCACHE):
        return {str(r.id).zfill(4): r.cov for r in pd.read_csv(COVCACHE, dtype={"id": str}).itertuples()}
    fp = lambda s: (lambda m: AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048) if m else None)(Chem.MolFromSmiles(str(s)))
    print("[motiv] SMRT fingerprints (coverage cache miss) ...", flush=True)
    S = [f for f in (fp(s) for s in pd.read_csv(SMRT_CSV)["smiles"]) if f]
    cov = {}
    for i in ids:
        g = glob.glob(os.path.join(ROOT, "*", f"{i}_rtdata_canonical_success.tsv"))
        if not g: continue
        df = pd.read_csv(g[0], sep="\t"); col = "smiles.std" if "smiles.std" in df.columns else "smiles"
        fps = [x for x in (fp(s) for s in df[col].dropna().unique()) if x]
        if fps:
            cov[i] = float(np.mean([max(DataStructs.BulkTanimotoSimilarity(q, S)) >= 0.7 for q in fps]))
    pd.DataFrame([(k, v) for k, v in cov.items()], columns=["id", "cov"]).to_csv(COVCACHE, index=False)
    return cov


def _style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_linewidth(0.6)
    ax.tick_params(direction="out", length=2.5, width=0.6)


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{OUT}/{name}.png", dpi=150, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    sc, tl = load_scores()
    ids = sorted((set(sc) & set(tl)) - DROP)          # collapse near-duplicates
    tl = {i: ROBUST_TL.get(i, tl[i]) for i in ids}    # robust classification for boundary datasets
    mode = {i: dataset_mode(f"report{i}", ROOT) for i in ids}
    cdist = condition_distance(ids)
    cov = molecular_coverage(ids)
    df = pd.DataFrame({"id": ids, "sc": [sc[i] for i in ids], "tl": [tl[i] for i in ids],
                       "mode": [mode[i] for i in ids],
                       "cdist": [cdist.get(i, np.nan) for i in ids],
                       "cov": [cov.get(i, np.nan) for i in ids]})
    df["difficult"] = df.tl < THR

    # (a) SC vs TL
    fig, ax = plt.subplots(figsize=(2.24, 2.24))
    lo = min(df.sc.min(), df.tl.min()) - 0.08
    ax.plot([lo, 1.05], [lo, 1.05], "k--", lw=0.8, alpha=0.7)
    ax.axhline(THR, color="gray", ls=":", lw=0.7); ax.axvline(THR, color="gray", ls=":", lw=0.7)
    ax.scatter(df.sc, df.tl, c=[RED if d else BLUE for d in df.difficult], s=30, edgecolors="black",
               linewidths=[1.6 if m == "HILIC" else 0.4 for m in df["mode"]])
    ax.set_xlim(lo, 1.05); ax.set_ylim(lo, 1.05); ax.set_aspect("equal")
    ax.set_xlabel("From-scratch $R^2$"); ax.set_ylabel("Transfer-learning $R^2$"); _style(ax)
    ax.legend(handles=[Line2D([0], [0], marker="o", color="w", mfc=BLUE, mec="k", ms=4.5, label="Satisfactory ($R^2\\geq0.8$)"),
                       Line2D([0], [0], marker="o", color="w", mfc=RED, mec="k", ms=4.5, label="TL-difficult ($<0.8$)"),
                       Line2D([0], [0], marker="o", color="w", mfc="w", mec="k", mew=1.4, ms=4.5, label="HILIC (cross-mode)")],
              loc="lower right", fontsize=5.2, framealpha=0.9, handletextpad=0.25, borderpad=0.25,
              labelspacing=0.3, borderaxespad=0.3)
    _save(fig, "motiv_sc_vs_tl")

    # (b),(c) marginals
    for xcol, xlabel, name in [
        ("cdist", "Condition distance to SMRT\n(LC metadata)", "motiv_condition"),
        ("cov",   "Molecular overlap with SMRT\n(Tanimoto $\\geq0.7$)", "motiv_molecular")]:
        d = df.dropna(subset=[xcol]); x, y = d[xcol].to_numpy(), d.tl.to_numpy()
        r, p = pearsonr(x, y); b1, b0 = np.polyfit(x, y, 1)
        fig, ax = plt.subplots(figsize=(2.24, 2.24))
        ax.axhline(THR, color="gray", ls=":", lw=0.7)
        xs = np.linspace(x.min(), x.max(), 50); ax.plot(xs, b0 + b1 * xs, "k", lw=1.0)
        ax.scatter(x, y, c=[RED if v < THR else BLUE for v in y], s=30, edgecolors="black", linewidths=0.4)
        ax.set_xlabel(xlabel); ax.set_ylabel("Transfer-learning $R^2$"); ax.set_ylim(-0.1, 1.05)
        ax.text(0.05, 0.06, f"$r={r:.2f}$, $p={p:.2g}$", transform=ax.transAxes, fontsize=7, va="bottom")
        _style(ax); _save(fig, name)
        print(f"[motiv] {name}: r={r:.3f} p={p:.3g} (n={len(d)})")
    print(f"[motiv] wrote motiv_sc_vs_tl / motiv_condition / motiv_molecular -> {OUT}")


if __name__ == "__main__":
    main()
