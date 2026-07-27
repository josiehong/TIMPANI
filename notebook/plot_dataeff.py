#!/usr/bin/env python
"""Data-efficiency figure (fig:data_efficiency): downstream performance vs. target
train-set size on RepoRT~0183 (GIN, 5-fold CV), for SC / TL(SMRT) / TIMPANI(mode-pool).

TIMPANI uses the mode-matched pool (deployment-realistic, matching the main benchmark),
NOT SMRT-only; TL uses its standard single upstream source (METLIN-SMRT). Sizes are the
target TRAIN-fold cap (test untouched); 0183's 5-fold train fold holds ~92 compounds, so the
largest point is the full fold (labelled 92).

Input : results_dataeff/summary.csv  (rows sc_n{N}/tl_n{N}/tp_n{N}_report0183)
Output: doc/latex/figure/performance_sample_{r2,medae}.pdf  (two subfigures of fig:data_efficiency)
Run   : python notebook/plot_dataeff.py   (from repo root)
"""
import os, csv, warnings
warnings.filterwarnings("ignore")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({   # shared figure style (matches Figs 1, 2, 3, 5)
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})

SUMMARY = "results_dataeff/summary.csv"
OUT = "doc/latex/figure"
SIZES = [40, 60, 80, 92]
# SC gray, TL cornflowerblue, TIMPANI tomato
SERIES = [("sc", "SC", "0.55", "o", "--"),
          ("tl", "TL", "cornflowerblue", "s", "--"),
          ("tp", "TIMPANI", "tomato", "D", "-")]


def load():
    d = {}
    for r in csv.reader(open(SUMMARY)):
        if not r or r[0] == "method":
            continue
        d[r[0]] = dict(MedAE=float(r[4]), MedAE_sd=float(r[5]),
                       R2=float(r[6]), R2_sd=float(r[7]))
    return d


SP = "/tmp/claude-1925116/-data-yuhhong-TIMPANI/64dd76f7-892e-41e4-b4e4-6d2b2e44ad78/scratchpad"


def main():
    d = load()
    # R2 (top) and MedAE (bottom) share the training-size x-axis -> stacked, one figure.
    fig, (ar, am) = plt.subplots(2, 1, sharex=True, figsize=(2.4, 2.6),
                                 gridspec_kw={"hspace": 0.13})
    for pfx, lab, col, mk, ls in SERIES:
        for ax, metric in ((ar, "R2"), (am, "MedAE")):
            y = [d[f"{pfx}_n{n}"][metric] for n in SIZES]
            e = [d[f"{pfx}_n{n}"][f"{metric}_sd"] for n in SIZES]
            ax.errorbar(SIZES, y, yerr=e, label=(lab if ax is ar else "_"), color=col,
                        marker=mk, ls=ls, ms=3, lw=1.3, capsize=2, elinewidth=0.7, alpha=0.9)
    ar.set_ylabel("$R^2$"); am.set_ylabel("MedAE (min)")
    am.set_xlabel("Training compounds"); am.set_xticks(SIZES)
    ar.legend(loc="upper left", framealpha=0.9, handletextpad=0.4, borderpad=0.3, labelspacing=0.25,
              markerscale=0.35)
    for ax in (ar, am):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_linewidth(0.6)
        ax.tick_params(direction="out", length=2.5, width=0.6)
    fig.tight_layout()
    fig.savefig(f"{OUT}/performance_sample.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{SP}/performance_sample.png", dpi=150, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("[dataeff] wrote performance_sample.pdf")
    print("size |   SC R2  TL R2  TP R2  |  SC Med  TL Med  TP Med")
    for n in SIZES:
        print(f" {n:3d} | {d[f'sc_n{n}']['R2']:6.2f} {d[f'tl_n{n}']['R2']:6.2f} {d[f'tp_n{n}']['R2']:6.2f}  | "
              f"{d[f'sc_n{n}']['MedAE']:7.2f} {d[f'tl_n{n}']['MedAE']:7.2f} {d[f'tp_n{n}']['MedAE']:7.2f}")


if __name__ == "__main__":
    main()
