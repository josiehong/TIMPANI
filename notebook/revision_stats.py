#!/usr/bin/env python
"""Statistics for the revision experiments (scripts/run_revision.sh).

Run from the repository root; prints markdown and writes results_revision/analysis.md:

    python notebook/revision_stats.py

The target dataset is the unit of inference: each target contributes its mean
over CV folds, and p is a paired Wilcoxon test on those means. Sections whose
result files are incomplete are skipped.
"""
import glob
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

REV = "results_revision"
SCREEN = "results_screen_rerun"
T10 = ["report0027", "report0183", "report0185", "report0180", "report0262",
       "report0263", "report0264", "report0382", "report0401", "report0420"]
MERGED = {"report0184", "report0383"}           # merged into 0183 and 0382 in the paper
FRESH_SEEDS = (43, 44)                          # fresh CV partitions; 42 is the paper's
GRT = "baselines/results"

PATHS = {
    "SC": SCREEN + "/scratch_gin_{t}.csv",
    "TL": SCREEN + "/tl_gin_{t}.csv",
    "TIMPANI": ("results_timp_benchmark_gin/timp_gin_{t}.csv",
                REV + "/all_targets/timp_gin_{t}.csv"),
    "Pool TL": REV + "/pool_tl/pooltl_{t}.csv",
    "Pooled ERM": REV + "/pooled_erm/pooled_erm_{t}.csv",
    "TIMPANI without meta-learning": REV + "/no_meta/timp_noinner_{t}.csv",
    "TIMPANI, compound-disjoint": REV + "/compound_disjoint/timp_disjoint_{t}.csv",
}
for k in (1, 3, 5):
    PATHS[f"Nearest-source TL, k = {k}"] = REV + f"/nearest_source/pooltl_top{k}_{{t}}.csv"
for s in FRESH_SEEDS:
    PATHS[f"TL, seed {s}"] = REV + f"/fold_seed/tl_fs{s}_{{t}}.csv"
    PATHS[f"TIMPANI, seed {s}"] = REV + f"/fold_seed/timp_fs{s}_{{t}}.csv"
    PATHS[f"TIMPANI, compound-disjoint, seed {s}"] = (
        REV + f"/compound_disjoint/timp_disjoint_fs{s}_{{t}}.csv")
SCAFFOLD_ARMS = (("scratch", "SC"), ("tl", "TL"), ("pooltl", "Pool TL"), ("timp", "TIMPANI"))
for arm, name in SCAFFOLD_ARMS:            # run_revision.sh scaffold: seed 42 has no suffix
    PATHS[f"{name}, scaffold"] = REV + f"/scaffold/{arm}_scaf_{{t}}.csv"
    for s in FRESH_SEEDS:
        PATHS[f"{name}, scaffold, seed {s}"] = REV + f"/scaffold/{arm}_scaf_fs{s}_{{t}}.csv"

LINES = []


def say(s=""):
    LINES.append(s)
    print(s)


def folds(name, t):
    """Per-fold R2 and MedAE of method ``name`` on target ``t``, or None if incomplete."""
    for template in np.atleast_1d(PATHS[name]):
        path = template.format(t=t)
        if os.path.exists(path):
            df = pd.read_csv(path).set_index("fold")[["R2", "MedAE"]]
            if len(df) >= 5:
                return df
    return None


def fmt_p(p):
    return "<0.001" if p < 1e-3 else f"{p:.2g}"


def wilcoxon_p(x, y):
    return 1.0 if np.allclose(x, y) else float(wilcoxon(x, y).pvalue)


def signflip_p(d):
    """Exact two-sided sign-flip permutation test on the mean of ``d``."""
    signs = np.array(list(itertools.product([-1, 1], repeat=len(d))))
    return float((np.abs(signs @ d) / len(d) >= abs(d.mean()) - 1e-12).mean())


def cluster_bootstrap(deltas, n_boot=10000):
    """95% CI of the mean difference, resampling targets and then folds within each."""
    rng = np.random.RandomState(0)
    keys, out = list(deltas), np.empty(n_boot)
    for b in range(n_boot):
        out[b] = np.mean([deltas[keys[i]][rng.randint(0, len(deltas[keys[i]]),
                                                      len(deltas[keys[i]]))].mean()
                          for i in rng.randint(0, len(keys), len(keys))])
    return np.percentile(out, [2.5, 97.5])


def holm(ps):
    """Holm-adjusted p-values."""
    ps = np.asarray(ps)
    adj, run = np.empty(len(ps)), 0.0
    for rank, i in enumerate(np.argsort(ps)):
        run = max(run, (len(ps) - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def compare(pairs, targets):
    """Dataset-level comparison of method b against method a.

    ``pairs`` lists (a, b) method names, one per CV partition; each target's folds
    are pooled over the partitions. Returns None unless every target has results.
    """
    per_target = {}
    for t in targets:
        runs = [(folds(a, t), folds(b, t)) for a, b in pairs]
        if any(fa is None or fb is None for fa, fb in runs):
            return None
        idx = [fa.index.intersection(fb.index) for fa, fb in runs]
        per_target[t] = (pd.concat([fa.loc[i] for (fa, _), i in zip(runs, idx)]),
                         pd.concat([fb.loc[i] for (_, fb), i in zip(runs, idx)]))
    x = np.array([fa.R2.mean() for fa, _ in per_target.values()])
    y = np.array([fb.R2.mean() for _, fb in per_target.values()])
    return dict(
        n=len(x), a=x.mean(), b=y.mean(), d=(y - x).mean(), wins=int((y > x).sum()),
        p=wilcoxon_p(y, x), p_flip=signflip_p(y - x) if len(x) <= 16 else np.nan,
        med_a=np.mean([fa.MedAE.mean() for fa, _ in per_target.values()]),
        med_b=np.mean([fb.MedAE.mean() for _, fb in per_target.values()]),
        deltas={t: fb.R2.values - fa.R2.values for t, (fa, fb) in per_target.items()},
        p_target={t: wilcoxon_p(fb.R2.values, fa.R2.values)
                  for t, (fa, fb) in per_target.items()})


def table(title, rows, a="TL", b="TIMPANI"):
    """Markdown table of compare() results; rows are (label, result or None)."""
    rows = [(label, r) for label, r in rows if r is not None]
    say(f"## {title}")
    say()
    if not rows:
        say("Skipped: results incomplete.")
        say()
        return
    say(f"| Setting | n | {a} R² | {b} R² | ΔR² | {b} better on | p | sign-flip p "
        f"| {a} MedAE | {b} MedAE |")
    say("|---|---|---|---|---|---|---|---|---|---|")
    for label, r in rows:
        flip = "" if np.isnan(r["p_flip"]) else fmt_p(r["p_flip"])
        say(f"| {label} | {r['n']} | {r['a']:.3f} | {r['b']:.3f} | {r['d']:+.3f} "
            f"| {r['wins']}/{r['n']} | {fmt_p(r['p'])} | {flip} "
            f"| {r['med_a']:.3f} | {r['med_b']:.3f} |")
    say()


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


def target_features(targets):
    """TL R², dataset size, mode and condition distance to METLIN-SMRT per target."""
    feat = pd.DataFrame(index=targets)
    feat["tl"] = [folds("TL", t).R2.mean() for t in targets]
    modes = dataset_modes(targets)
    feat["mode"] = [modes[t] for t in targets]
    sizes = pd.read_csv(f"{SCREEN}/tl_regression_features.csv").set_index("dataset")
    feat["size"] = sizes.dataset_size.reindex(targets)
    cache = f"{REV}/cond_distance.csv"
    if not os.path.exists(cache):               # needs the RepoRT metadata
        sys.path.insert(0, "notebook")
        from plot_motivation_robust import condition_distance
        screened = [os.path.basename(p)[len("tl_gin_report"):-4]
                    for p in glob.glob(f"{SCREEN}/tl_gin_report*.csv")]
        dist = condition_distance(sorted(screened))
        pd.DataFrame({"dataset": [f"report{i}" for i in dist],
                      "cond_distance": list(dist.values())}).to_csv(cache, index=False)
    feat["dist"] = pd.read_csv(cache).set_index("dataset").cond_distance.reindex(targets)
    return feat


def all_targets():
    screened = sorted(os.path.basename(p)[len("tl_gin_"):-4]
                      for p in glob.glob(f"{SCREEN}/tl_gin_report*.csv"))
    eligible = [t for t in screened if t not in MERGED]
    missing = [t for t in eligible if folds("TIMPANI", t) is None]
    if missing:
        table("All eligible targets", [])
        say(f"Missing TIMPANI results: {' '.join(missing)}")
        say()
        return
    f = target_features(eligible)
    lo, hi = f[["size", "dist"]].quantile([1 / 3, 2 / 3]).values

    def sub(mask):
        return compare([("TL", "TIMPANI")], list(f.index[mask]))

    table("All eligible targets, unselected and by difficulty", [
        ("All eligible datasets", sub(f.tl.notna())),
        ("TL R² < 0.8", sub(f.tl < 0.8)),
        ("TL R² ≥ 0.8", sub(f.tl >= 0.8)),
        ("Condition distance, farthest third", sub(f.dist > hi[1])),
        ("Condition distance, nearest third", sub(f.dist <= lo[1])),
        ("HILIC targets (mode mismatch)", sub(f["mode"] == "HILIC")),
        ("RP targets", sub(f["mode"] == "RP")),
        ("Sample size, smallest third", sub(f["size"] <= lo[0])),
        ("Sample size, largest third", sub(f["size"] > hi[0])),
    ])


def fold_splits():
    splits = [(42, "TL", "TIMPANI")] + [
        (s, f"TL, seed {s}", f"TIMPANI, seed {s}") for s in FRESH_SEEDS]
    rows = [(f"Fold seed {s}", compare([(a, b)], T10)) for s, a, b in splits]
    pooled = compare([(a, b) for _, a, b in splits], T10)
    table("Ten TL-difficult targets on independent fold splits",
          rows + [("Pooled over fold seeds", pooled)])
    for label, r in rows:
        if r is not None:
            lo, hi = cluster_bootstrap(r["deltas"])
            say(f"- {label}: clustered bootstrap 95% CI of ΔR² [{lo:+.3f}, {hi:+.3f}].")
    if pooled is not None:
        adj = holm(list(pooled["p_target"].values()))
        sig = [t[6:] for t, q in zip(pooled["p_target"], adj) if q < 0.05]
        say(f"- Per-target Wilcoxon on pooled folds, Holm-adjusted: {len(sig)}/10 "
            f"significant ({' '.join(sig)}).")
    say()


def controls():
    names = ["SC", "TL", "Pool TL", "Pooled ERM", "TIMPANI without meta-learning"]
    names += [f"Nearest-source TL, k = {k}" for k in (1, 3, 5)]
    table("TIMPANI against controls (ten TL-difficult targets, seed 42)",
          [(n, compare([(n, "TIMPANI")], T10)) for n in names], a="control")


def stricter_splits():
    disjoint = [("TL", "TIMPANI, compound-disjoint")] + [
        (f"TL, seed {s}", f"TIMPANI, compound-disjoint, seed {s}") for s in FRESH_SEEDS]
    table("Stricter splits (ten TL-difficult targets)", [
        ("Compound-disjoint pool, seed 42", compare(disjoint[:1], T10)),
        ("Compound-disjoint pool, pooled over fold seeds", compare(disjoint, T10)),
    ] + scaffold_rows(), a="baseline")


def scaffold_rows():
    """Scaffold split against each baseline: per fold seed, and pooled over the fresh seeds."""
    rows = []
    for _, base in SCAFFOLD_ARMS[:-1]:
        pairs = {42: (f"{base}, scaffold", "TIMPANI, scaffold")}
        pairs.update({s: (f"{base}, scaffold, seed {s}", f"TIMPANI, scaffold, seed {s}")
                      for s in FRESH_SEEDS})
        for s, pair in pairs.items():
            rows.append((f"Scaffold split vs. {base}, seed {s}", compare([pair], T10)))
        rows.append((f"Scaffold split vs. {base}, pooled over seeds "
                     f"{', '.join(map(str, FRESH_SEEDS))}",
                     compare([pairs[s] for s in FRESH_SEEDS], T10)))
    return rows


def metadata():
    say("## Graphormer-RT target metadata (ten TL-difficult targets, seed 42)")
    say()
    variants = [("Correct", "stienstra2025", GRT),
                ("Missing (Table 3)", "stienstra2025_field100", GRT),
                ("Permuted", "stienstra2025_shuffle100", f"{REV}/metadata")]
    say("| Target metadata | Mean R² with fine-tuning | Median R² without fine-tuning |")
    say("|---|---|---|")
    for label, method, ft_dir in variants:
        cells = []
        for d, stat in ((ft_dir, np.mean), (f"{REV}/metadata/noft", np.median)):
            paths = [f"{d}/{method}_{t}.csv" for t in T10]
            cells.append(f"{stat([pd.read_csv(p).R2.mean() for p in paths]):.3f}"
                         if all(os.path.exists(p) for p in paths) else "-")
        say(f"| {label} | {cells[0]} | {cells[1]} |")
    say()


def divergence():
    """External baselines: a fold diverges when R² is below 0 or missing."""
    files = glob.glob(f"{GRT}/*_report*.csv")
    if not files:
        return
    df = pd.concat(map(pd.read_csv, files), ignore_index=True)
    df = df[df.target_dataset.isin(T10)]
    say("## External baselines: diverged folds (R² < 0)")
    say()
    say("| Method | Diverged folds | Targets affected | Median R² of converged folds |")
    say("|---|---|---|---|")
    for method, g in df.groupby("method"):
        bad = g.R2.isna() | (g.R2 < 0)
        say(f"| {method} | {bad.sum()}/{len(g)} | {g[bad].target_dataset.nunique()}/"
            f"{g.target_dataset.nunique()} | {g.R2[~bad].median():.2f} |")
    say()


if __name__ == "__main__":
    say("# Revision statistics")
    say()
    for section in (all_targets, fold_splits, controls, stricter_splits, metadata, divergence):
        section()
    os.makedirs(REV, exist_ok=True)
    with open(f"{REV}/analysis.md", "w") as fh:
        fh.write("\n".join(LINES) + "\n")
