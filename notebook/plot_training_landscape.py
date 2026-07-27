#!/usr/bin/env python
"""Figure 2 (fig:training_strategy): 2D conceptual schematic of TIMPANI, two panels saved
SEPARATELY (composed as LaTeX subfigures) sharing the parameter axis so the same weights are read
under two losses. Panel indices (a)/(b) are added by LaTeX, not baked into the images.

  upstream: the pre-training objective. Several upstream-task losses (thin) AND the target loss
      (gold) both contribute; TIMPANI descends their combined objective (bold, the mean over the
      pool and the target anchor) and sits at its minimum. Single-source TL instead sits at ONE
      upstream task's minimum.
  target: the target-task loss (the downstream objective). Those same parameter values -- TL is
      far up the target loss (a poor initialization), while TIMPANI lies next to the optimum
      theta_t (target anchoring pulls its objective toward theta_t).

Panels share identical left/right margins (fixed, not bbox-tight) so the TL and TIMPANI guides
line up when the subfigures are stacked. Illustrative curves, no data. Run:
    python notebook/plot_training_landscape.py [OUT_DIR]   # default doc/latex/figure/
"""
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch

OUT_DIR = sys.argv[1] if len(sys.argv) > 1 else "doc/latex/figure"

NATURE = {   # font sizes matched to Figure 1 (plot_rt_correlation.py)
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
}

TL_C, TIMP_C = "cornflowerblue", "tomato"
# each method matches the curve it optimizes: TL -> its upstream source (blue); TIMPANI -> the
# combined loss (tomato); target loss -> goldenrod; other pooled upstream tasks -> neutral gray.
UP_C, TGT_C, OBJ_C = "#c8ccd4", "#A569BD", "tomato"
# irregular upstream tasks: (center, depth, width) -- hand-picked to look random but reproducible.
TASKS = [
    (2.30, 0.82, 0.45),   # single-source TL trains on this task (left outlier, off-target)
    (3.75, 0.70, 0.55),
    (4.45, 0.84, 0.44),
    (4.95, 0.70, 0.50),
]
TT, ST = 4.0, 0.55                # target optimum theta_t and target well width
C_TL = TASKS[0][0]
XLIM = (1.4, 5.4)

TH = np.linspace(*XLIM, 600)


def task(th, c, d, w):
    return 1.0 - d * np.exp(-((th - c) ** 2) / (2 * w ** 2))


def target(th):
    return 1.0 - 0.9 * np.exp(-((th - TT) ** 2) / (2 * ST ** 2))


def objective(th):
    """What TIMPANI descends: mean over the upstream pool AND the target anchor."""
    return np.mean([task(th, c, d, w) for c, d, w in TASKS] + [target(th)], axis=0)


TL_LOSS = task(C_TL, *TASKS[0])                 # TL sits at its source's minimum
TH_M = float(TH[np.argmin(objective(TH))])      # TIMPANI sits at the combined objective's minimum


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(direction="out", length=2.2, width=0.5)
    ax.set_ylim(0.0, 1.16)
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlim(*XLIM)
    ax.set_xticks([])
    ax.set_ylabel("Loss")
    for th_v, c in ((C_TL, TL_C), (TH_M, TIMP_C)):   # guides linking the two panels
        ax.axvline(th_v, color=c, ls=":", lw=0.7, alpha=0.6, zorder=1)


def save(fig, out):
    # both panels share XLIM and keep every artist inside the axes (legend, labels), so a tight
    # crop trims identical left/right extents -> the TL/TIMPANI guides stay aligned when stacked.
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(os.path.splitext(out)[0] + ".png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def draw_combined(out):
    """Two stacked loss panels in one figure with zero gap, so the vertical guides run continuously
    and connect each initialisation (top: its own objective) to the same weights on the target loss
    (bottom). Top: losses (solid) and objectives (dashed). Bottom: the target loss."""
    fig, (axa, axb) = plt.subplots(2, 1, sharex=True, figsize=(3.3, 2.55),
                                   gridspec_kw={"hspace": 0.09})
    for ax in (axa, axb):   # per-panel guides; connector lines below bridge the small margin
        ax.axvline(C_TL, color=TL_C, ls=":", lw=0.8, alpha=0.75, zorder=1)
        ax.axvline(TH_M, color=TIMP_C, ls=":", lw=0.8, alpha=0.75, zorder=1)

    # ---- (a) upstream losses + target loss (solid) and the two objectives (dashed)
    for c, d, w in TASKS:
        axa.plot(TH, task(TH, c, d, w), color=UP_C, lw=1.0, zorder=2)
    axa.plot(TH, target(TH), color=TGT_C, lw=1.0, zorder=3)
    axa.plot(TH, task(TH, *TASKS[0]), color=TL_C, lw=1.2, ls="--", zorder=4)
    axa.plot(TH, objective(TH), color=OBJ_C, lw=1.4, ls="--", zorder=5)
    axa.scatter([C_TL], [TL_LOSS], s=46, c=TL_C, edgecolors="black", linewidths=0.6, zorder=8)
    axa.scatter([TH_M], [objective(TH_M)], s=46, c=TIMP_C, edgecolors="black", linewidths=0.6, zorder=8)
    axa.text(C_TL + 0.12, TL_LOSS - 0.02, "Initialization\nfrom TL", ha="left", va="top",
             color="black", fontsize=6)
    axa.text(TH_M + 0.12, objective(TH_M) - 0.02, "Initialization\nfrom TIMPANI", ha="left", va="top",
             color="black", fontsize=6)
    axa.set_ylabel("Pre-training\nloss")

    # ---- (b) the target-task loss; same guides connect the initialisations from (a)
    axb.plot(TH, target(TH), color=TGT_C, lw=1.0, zorder=3)
    axb.scatter([C_TL], [target(C_TL)], s=46, c=TL_C, edgecolors="black", linewidths=0.6, zorder=8)
    axb.scatter([TH_M], [target(TH_M)], s=46, c=TIMP_C, edgecolors="black", linewidths=0.6, zorder=8)
    axb.scatter([TT], [target(TT)], s=150, marker="*", c=TGT_C, edgecolors="black", linewidths=0.6, zorder=9)
    axb.text(TT, target(TT) + 0.13, r"$\Theta_\mathrm{t}$", ha="center", va="bottom", fontsize=7)
    axb.set_ylabel("Fine-tuning\nloss")
    axb.set_xlabel(r"Model parameters $\Theta$")

    for ax in (axa, axb):
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.set_ylim(-0.08, 1.16); ax.set_yticks([])   # illustrative curves -> no numeric scale
        ax.set_xlim(*XLIM); ax.set_xticks([])
        ax.tick_params(direction="out", length=2.2, width=0.5)

    # connector lines across the small margin so each guide reads as one continuous dotted line
    for th_v, c in ((C_TL, TL_C), (TH_M, TIMP_C)):
        fig.add_artist(ConnectionPatch(xyA=(th_v, -0.08), coordsA=axa.transData,
                                       xyB=(th_v, 1.16), coordsB=axb.transData,
                                       color=c, ls=":", lw=0.8, alpha=0.75, zorder=1))

    leg = axb.legend(handles=[   # shared legend, lower-left corner of the bottom panel
        Line2D([0], [0], color=UP_C, lw=1.0, label="Upstream losses"),
        Line2D([0], [0], color=TGT_C, lw=1.0, label="Target loss"),
        Line2D([0], [0], color=TL_C, lw=1.2, ls="--", label="TL objective"),
        Line2D([0], [0], color=OBJ_C, lw=1.4, ls="--", label="TIMPANI objective"),
    ], loc="lower left", frameon=True, framealpha=0.85, edgecolor="none",
        handlelength=1.6, labelspacing=0.3, borderpad=0.3)
    leg.get_frame().set_facecolor("white")
    save(fig, out)


def main():
    plt.rcParams.update(NATURE)
    draw_combined(os.path.join(OUT_DIR, "training_landscape.pdf"))
    print(f"[landscape] theta_t={TT} TIMPANI(obj-min) at theta={TH_M:.2f}; "
          f"TL: up={TL_LOSS:.2f} tg={target(C_TL):.2f} | TIMPANI tg={target(TH_M):.2f} | "
          f"target_min={target(TT):.2f}")
    print(f"[landscape] wrote training_landscape to {OUT_DIR}")


if __name__ == "__main__":
    main()
