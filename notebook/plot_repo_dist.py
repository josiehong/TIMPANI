#!/usr/bin/env python
"""RepoRT compound-count distribution (appendix, fig:repo_dist).

Counts compounds per RepoRT study from the canonical (fallback: isomeric) success tables and
plots the distribution on a log x-axis, the only scale that fits the 3--80,038 range. The figure
makes the paper's premise concrete: most conditions are data-scarce (median ~83, over half under
100 compounds), while a single giant source (METLIN-SMRT, 80,038) is the lone large dataset that
conventional single-source TL leans on.

Input : data/RepoRT/processed_data/<id>/<id>_rtdata_canonical_success.tsv  (per study)
Output: doc/latex/figure/repo_dist.pdf (+ scratchpad .png)
Run   : python notebook/plot_repo_dist.py   (from repo root)
"""
import os, glob, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({   # shared figure style (matches Figs 1-5)
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})

ROOT = "data/RepoRT/processed_data"
OUT = "doc/latex/figure"
SP = "/tmp/claude-1925116/-data-yuhhong-TIMPANI/64dd76f7-892e-41e4-b4e4-6d2b2e84ad78/scratchpad"
SMRT = 80038          # METLIN-SMRT, RepoRT 0186 (the lone large single-source)


def counts():
    n = []
    for d in sorted(glob.glob(os.path.join(ROOT, "*/"))):
        sid = os.path.basename(d.rstrip("/"))
        g = (glob.glob(os.path.join(d, f"{sid}_rtdata_canonical_success.tsv"))
             or glob.glob(os.path.join(d, f"{sid}_rtdata_isomeric_success.tsv")))
        if not g:
            continue
        try:
            n.append(len(pd.read_csv(g[0], sep="\t")))
        except Exception:
            pass
    return np.array(sorted(n))


def main():
    os.makedirs(OUT, exist_ok=True)
    n = counts()
    med = np.median(n)
    bins = np.logspace(np.log10(max(n.min(), 1)), np.log10(n.max()), 26)

    fig, ax = plt.subplots(figsize=(3.3, 1.7))
    ax.hist(n, bins=bins, color="cornflowerblue", edgecolor="white", linewidth=0.3)
    ax.set_xscale("log")

    # benchmark-target band (100-300 compounds) and the >100 screening cutoff
    ax.axvspan(100, 300, color="tomato", alpha=0.12, zorder=0)
    ax.axvline(100, color="gray", ls=":", lw=0.8)
    ax.axvline(med, color="black", ls="--", lw=0.8)

    ymax = ax.get_ylim()[1]
    ax.text(med * 1.05, ymax * 0.96, f"median {med:.0f}", fontsize=6, va="top", ha="left")
    ax.text(190, ymax * 0.62, "benchmark\ntargets", fontsize=5.6, ha="center", va="top", color="tomato")
    ax.annotate("METLIN-SMRT\n(single-source TL)", xy=(SMRT, 1), xytext=(SMRT * 0.5, ymax * 0.5),
                fontsize=5.6, ha="right", va="center",
                arrowprops=dict(arrowstyle="->", lw=0.6, color="black"))

    ax.set_xlabel("Compounds per RepoRT dataset (log scale)")
    ax.set_ylabel("Number of datasets")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(direction="out", length=2.5, width=0.6)

    fig.tight_layout()
    fig.savefig(f"{OUT}/repo_dist.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{SP}/repo_dist.png", dpi=150, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"[repo_dist] {len(n)} studies; median={med:.0f}; "
          f"<100={(n<100).mean()*100:.0f}%; max={n.max()}; wrote repo_dist.pdf")


if __name__ == "__main__":
    main()
