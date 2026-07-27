#!/usr/bin/env python
"""Experimental-setup figure (fig:pool_modes): a single Nature-style heatmap of pairwise
retention-time correlation across the mode-matched upstream pool, ordered by chromatographic mode.
Within-mode datasets correlate, cross-mode anti-correlate -- this is what justifies the mode-matched
pool used by TIMPANI. (The compound-count histogram of earlier versions is dropped.)

Pool = the void-filtered screened RepoRT datasets (>=100 eluting compounds; results_screen_rerun),
 minus the near-dup drops (0184/0383);
mode read from each dataset's *_info.tsv method.type. All data is local (RepoRT TSVs). Run:
    python notebook/plot_rt_correlation.py [OUT_PDF]   # default doc/latex/figure/pool_rt_correlation.pdf
"""
import os
import sys
import csv
import glob

import numpy as np
import pandas as pd
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.stats import pearsonr
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")

OUT = sys.argv[1] if len(sys.argv) > 1 else "doc/latex/figure/pool_rt_correlation.pdf"
DROP = {"report0184", "report0383"}
MIN_SHARED = 5   # min shared compounds for a retention-time correlation

# Nature-style rcParams: sans-serif, thin rules, small type, embedded editable fonts.
NATURE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
}


def _canon(smi):
    """Canonical 2D SMILES: strip atom maps and flatten stereochemistry, so SMRT (full-stereo SDF)
    and RepoRT (smiles.std) match at the 2D level the metadata-free GIN backbone operates on."""
    from rdkit import Chem
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    for a in m.GetAtoms():
        a.SetAtomMapNum(0)
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)


def load_dataset_rt(dataset_id, root):
    """{canonical-2D SMILES: mean RT} for one RepoRT dataset's isomeric-success TSV.
    Inlined from the former notebook/plot_gin_regression.py."""
    numeric = dataset_id.replace("report", "")
    files = glob.glob(os.path.join(root, "*", f"{numeric}_rtdata_isomeric_success.tsv"))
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


def dataset_mode(t, root):
    num = t.replace("report", "")
    for p in glob.glob(os.path.join(root, "*", f"{num}_info.tsv")):
        try:
            return str(pd.read_csv(p, sep="\t", nrows=1)["method.type"].iloc[0]).strip()
        except Exception:
            return "?"
    return "?"


def save(fig, out):
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=300)
    fig.savefig(os.path.splitext(out)[0] + ".png", bbox_inches="tight", dpi=300)


def main():
    cfg = yaml.safe_load(open("scripts/config_timp.yaml"))
    root = cfg["repo_rt_root"]
    tl = {r["target_dataset"] for r in csv.DictReader(open("results_screen_rerun/summary.csv"))
          if r["method"] == "tl_gin"}
    targets = sorted(t for t in tl if t not in DROP)
    modes = {t: dataset_mode(t, root) for t in targets}
    data = {t: load_dataset_rt(t, root) for t in targets}
    data = {t: d for t, d in data.items() if d}
    targets = [t for t in targets if t in data]
    order = sorted(targets, key=lambda t: (modes[t] != "RP", modes[t] != "HILIC", -len(data[t])))

    plt.rcParams.update(NATURE)
    fig, ax = plt.subplots(figsize=(2.05, 2.05))   # trimmed so the tight-cropped width matches a,b,c

    # pairwise RT-correlation heatmap, ordered by mode (single-hue colormap)
    n = len(order)
    M = np.full((n, n), np.nan)
    for i in range(n):
        di = data[order[i]]
        for j in range(n):
            if i == j:
                M[i, j] = 1.0; continue
            dj = data[order[j]]
            sh = set(di) & set(dj)
            if len(sh) >= MIN_SHARED:
                M[i, j] = pearsonr([di[s] for s in sh], [dj[s] for s in sh])[0]
    cmap = LinearSegmentedColormap.from_list("white_cfb", ["white", "cornflowerblue"])  # single-hue
    cmap.set_bad("lightgray")   # gray = <5 shared compounds
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-1, vmax=1, aspect="equal")
    n_rp = sum(modes[t] == "RP" for t in order)
    ax.axhline(n_rp - 0.5, color="k", lw=0.9); ax.axvline(n_rp - 0.5, color="k", lw=0.9)  # mode divider
    rp_c, hi_c = n_rp / 2 - 0.5, n_rp + (n - n_rp) / 2 - 0.5
    ax.set_xticks([rp_c, hi_c]); ax.set_xticklabels(["RP", "HILIC"])
    ax.set_yticks([rp_c, hi_c]); ax.set_yticklabels(["RP", "HILIC"], rotation=90, va="center")
    ax.tick_params(length=0)
    # no x-axis label: the RP/HILIC ticks label both axes, and the horizontal colorbar sits below
    # (a "Pool datasets" x-label would collide with it); the pool size is stated in the caption.
    for s in ax.spines.values():
        s.set_linewidth(0.6)
    # horizontal colorbar below keeps the figure width equal to the scatter panels (a,b,c,e,f),
    # so all six render at the same size when included at the same \linewidth.
    cb = fig.colorbar(im, ax=ax, orientation="horizontal", shrink=0.9, pad=0.12, aspect=26)
    cb.set_label("RT correlation (Pearson's $r$)", fontsize=7.5)
    cb.ax.tick_params(labelsize=7.5, width=0.6)
    cb.outline.set_linewidth(0.6)

    fig.tight_layout()
    save(fig, OUT)
    plt.close(fig)

    rp_idx = [k for k, t in enumerate(order) if modes[t] == "RP"]
    hi_idx = [k for k, t in enumerate(order) if modes[t] == "HILIC"]
    def block(rows, cols):
        v = [M[i, j] for i in rows for j in cols if i != j and not np.isnan(M[i, j])]
        return (round(np.mean(v), 3), len(v)) if v else (float("nan"), 0)
    print(f"[rt-corr] pool: {len(rp_idx)} RP + {len(hi_idx)} HILIC")
    print(f"[rt-corr] mean RT-corr within-RP={block(rp_idx, rp_idx)} within-HILIC={block(hi_idx, hi_idx)} "
          f"cross={block(rp_idx, hi_idx)}")
    print(f"[rt-corr] wrote {OUT} and {os.path.splitext(OUT)[0]}.png")


if __name__ == "__main__":
    main()
