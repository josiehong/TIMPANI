"""Per-dataset TL vs. TIMPANI R2 on all 36 eligible RepoRT datasets (GIN, 5-fold CV, seed 42).

One panel: TL R2 (x) vs. TIMPANI R2 (y), colored by chromatographic mode, with the y = x
diagonal (above it: TIMPANI better) and the TL R2 = 0.8 threshold that defines TL-difficult.
Writes doc/figures/all36_scatter.pdf (+ .png) and the per-dataset numbers behind it
(incl. molecular overlap) to results_revision/all36_per_dataset.csv.

Run from anywhere:  python notebook/plot_all36_scatter.py
"""
import glob
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # repo root
OUT = "doc/figures"
RP_C, HILIC_C, THR = "cornflowerblue", "darkorange", 0.8
T10 = ["report0027", "report0183", "report0185", "report0180", "report0262",
       "report0263", "report0264", "report0382", "report0401", "report0420"]
MERGED = {"report0184", "report0383"}          # near-duplicates collapsed into 0183 / 0382
LABEL = {"report0027", "report0183", "report0402"}   # points named in the text

plt.rcParams.update({   # shared figure style (matches Figs 1-5)
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7,
    "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 6,
    "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def folds(path):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    return None if len(df) < 5 else df.set_index("fold")


def dataset_modes(targets):
    """RP or HILIC for each target, from its RepoRT info.tsv (method.type)."""
    import yaml
    sys.path.insert(0, "scripts")
    from compute_pool_exclusion import CONFIG, dataset_mode
    root = yaml.safe_load(open(CONFIG))["repo_rt_root"]
    modes = {t: dataset_mode(t, root) for t in targets}
    bad = {t: m for t, m in modes.items() if m not in ("RP", "HILIC")}
    if bad:
        raise SystemExit(f"no RP/HILIC mode for {bad}: download RepoRT first "
                         f"(bash scripts/get_data.sh)")
    return modes


def timp(t):
    a = folds(f"results_timp_benchmark_gin/timp_gin_{t}.csv")
    return a if a is not None else folds(f"results_revision/all_targets/timp_gin_{t}.csv")


def load():
    ov = pd.read_csv("results_revision/overlap.csv").set_index("target")["identical_frac"]
    rows = []
    paths = sorted(glob.glob("results_screen_rerun/tl_gin_report*.csv"))
    modes = dataset_modes([os.path.basename(p)[7:-4] for p in paths])
    for p in paths:
        t = os.path.basename(p)[7:-4]
        if t in MERGED:
            continue
        a, b = folds(p), timp(t)
        if a is None or b is None:
            continue
        j = a.index.intersection(b.index)
        rows.append(dict(target=t, mode=modes[t], tl_difficult=t in T10,
                         tl_r2=a.loc[j, "R2"].mean(), timpani_r2=b.loc[j, "R2"].mean(),
                         tl_medae=a.loc[j, "MedAE"].mean(), timpani_medae=b.loc[j, "MedAE"].mean(),
                         overlap_pct=100 * ov[t] if t in ov.index else float("nan")))
    df = pd.DataFrame(rows)
    df["delta_r2"] = df.timpani_r2 - df.tl_r2
    assert len(df) == 36, len(df)
    return df


def main():
    df = load()
    os.makedirs(OUT, exist_ok=True)
    os.makedirs("results_revision", exist_ok=True)
    df.sort_values("tl_r2").to_csv("results_revision/all36_per_dataset.csv", index=False, float_format="%.4f")

    fig, ax = plt.subplots(figsize=(2.3, 2.1))
    ax.plot([0, 1], [0, 1], color="gray", lw=0.6, zorder=0)
    ax.axvline(THR, color="gray", ls=":", lw=0.7, zorder=0)
    for mode, c in (("RP", RP_C), ("HILIC", HILIC_C)):
        d = df[df["mode"] == mode]
        ax.scatter(d.tl_r2, d.timpani_r2, c=c, s=16, edgecolors="black", linewidths=0.3, zorder=2,
                   label=f"{mode} ({len(d)})")
    for _, r in df[df.target.isin(LABEL)].iterrows():
        ax.annotate(r.target[6:], (r.tl_r2, r.timpani_r2), xytext=(3, -1), textcoords="offset points",
                    fontsize=5.5, va="center")
    ax.set_xlim(0.15, 1.0); ax.set_ylim(0.15, 1.0); ax.set_aspect("equal")
    ax.set_xlabel(r"TL $R^2$"); ax.set_ylabel(r"TIMPANI $R^2$")
    ax.text(0.17, 0.96, "TIMPANI better", fontsize=5.5, color="0.35", va="top")
    ax.text(0.60, 0.40, "TL better", fontsize=5.5, color="0.35", rotation=45, rotation_mode="anchor")
    ax.legend(loc="lower right", frameon=False, handletextpad=0.2, borderaxespad=0.2, labelspacing=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{OUT}/all36_scatter.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(f"{OUT}/all36_scatter.png", dpi=200, bbox_inches="tight", pad_inches=0.02)
    print(f"[all36] {len(df)} datasets -> {OUT}/all36_scatter.pdf")


if __name__ == "__main__":
    main()
