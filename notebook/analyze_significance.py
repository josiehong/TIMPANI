#!/usr/bin/env python
"""Paired significance tests for the benchmark comparisons.

Pairs conventional-TL vs TIMPANI per-fold scores (matched seed 42, identical 5-fold splits) for
each of the ten TL-difficult targets, then reports:
  * per-dataset paired test across the 5 folds (Wilcoxon) on R2 and MedAE,
  * a signed-rank test across the ten datasets on per-dataset mean R2/MedAE,
  * a bootstrap 95% CI on the aggregate mean delta-R2 (over all 50 fold pairs),
  * a count of datasets where TIMPANI is significantly better,
  * GIN per-target p on seed 42, on the seed-43 partition and on both pooled (appendix table).

GIN:  TL  = results_screen_rerun/tl_gin_<t>.csv ; TIMPANI = results_timp_benchmark_gin/timp_gin_<t>.csv
GRT:  TL  = baselines/results/stienstra2025_<t>.csv ;
      TIMPANI = results_timp_benchmark_grt/timp_grt_<t>.csv
Seed 43: results_experiments/fold_seed/{tl,timp}_fs43_<t>.csv (run_experiments.sh fold-seed)
Run:  python notebook/analyze_significance.py   (from repo root)
"""
import os, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

TARGETS = ["report0027", "report0183", "report0185",           # HILIC
           "report0180", "report0262", "report0263", "report0264", "report0382", "report0401", "report0420"]  # RP
RNG = np.random.RandomState(0)


def load_folds(path):
    """Return {fold: (R2, MedAE)} from a per-fold results CSV, or None if absent."""
    if not path or not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    return {int(r.fold): (float(r.R2), float(r.MedAE)) for r in df.itertuples()}


def pair(backbone):
    """Yield (target, tl_dict, tp_dict) with folds aligned; skip targets missing either side."""
    for t in TARGETS:
        if backbone == "gin":
            tl = load_folds(f"results_screen_rerun/tl_gin_{t}.csv")
            tp = load_folds(f"results_timp_benchmark_gin/timp_gin_{t}.csv")
        else:
            tl = load_folds(f"baselines/results/stienstra2025_{t}.csv")
            tp = load_folds(f"results_timp_benchmark_grt/timp_grt_{t}.csv")
        if tl is None or tp is None:
            print(f"  [skip {t}] missing {'TL' if tl is None else ''}{'TIMPANI' if tp is None else ''}")
            continue
        yield t, tl, tp


def run(backbone):
    print(f"\n{'='*70}\n{backbone.upper()}: conventional TL vs TIMPANI\n{'='*70}")
    per_ds = []              # (target, dR2_mean, p_fold_R2, dMed_mean)
    all_dR2 = []             # every fold-level delta-R2 (for bootstrap)
    tl_means_r2, tp_means_r2, tl_means_md, tp_means_md = [], [], [], []
    for t, tl, tp in pair(backbone):
        folds = sorted(set(tl) & set(tp))
        r2_tl = np.array([tl[f][0] for f in folds]); r2_tp = np.array([tp[f][0] for f in folds])
        md_tl = np.array([tl[f][1] for f in folds]); md_tp = np.array([tp[f][1] for f in folds])
        dR2 = r2_tp - r2_tl
        all_dR2.extend(dR2.tolist())
        # per-dataset paired test across folds (need >=1 nonzero difference)
        try:
            p_r2 = wilcoxon(r2_tp, r2_tl).pvalue if np.any(dR2 != 0) else 1.0
        except ValueError:
            p_r2 = np.nan
        per_ds.append((t, dR2.mean(), p_r2, (md_tp - md_tl).mean()))
        tl_means_r2.append(r2_tl.mean()); tp_means_r2.append(r2_tp.mean())
        tl_means_md.append(md_tl.mean()); tp_means_md.append(md_tp.mean())
        star = "*" if (p_r2 < 0.05) else " "
        print(f"  {t}: dR2={dR2.mean():+.3f} (fold p={p_r2:.3f}){star}   dMedAE={(md_tp-md_tl).mean():+.2f} min")

    n = len(per_ds)
    tl_means_r2, tp_means_r2 = np.array(tl_means_r2), np.array(tp_means_r2)
    tl_means_md, tp_means_md = np.array(tl_means_md), np.array(tp_means_md)
    # signed-rank across datasets (paired on per-dataset means)
    w_r2 = wilcoxon(tp_means_r2, tl_means_r2)
    w_md = wilcoxon(tp_means_md, tl_means_md)
    # bootstrap 95% CI on aggregate mean delta-R2 over all fold pairs
    a = np.array(all_dR2); boot = [RNG.choice(a, len(a), replace=True).mean() for _ in range(10000)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    n_sig = sum(1 for _, d, p, _ in per_ds if p < 0.05 and d > 0)
    n_better = sum(1 for _, d, _, _ in per_ds if d > 0)

    print(f"\n  --- aggregate over {n} datasets ---")
    print(f"  mean R2:  TL {tl_means_r2.mean():.3f} -> TIMPANI {tp_means_r2.mean():.3f}  (delta {tp_means_r2.mean()-tl_means_r2.mean():+.3f})")
    print(f"  mean MedAE: TL {tl_means_md.mean():.3f} -> TIMPANI {tp_means_md.mean():.3f} min")
    print(f"  across-dataset signed-rank (R2):   W={w_r2.statistic:.1f}, p={w_r2.pvalue:.4f}")
    print(f"  across-dataset signed-rank (MedAE): W={w_md.statistic:.1f}, p={w_md.pvalue:.4f}")
    print(f"  bootstrap 95% CI on aggregate mean dR2 (fold-level): [{lo:+.3f}, {hi:+.3f}]")
    print(f"  TIMPANI higher R2 on {n_better}/{n}; significantly higher (fold p<0.05) on {n_sig}/{n}")


def per_target_seeds():
    """GIN per-target Wilcoxon p on R2: seed 42, seed 43 and the ten pooled fold pairs."""
    print(f"\n{'='*70}\nGIN per target: p42, p43, pooled\n{'='*70}")
    fs = "results_experiments/fold_seed/{}_fs43_{}.csv"
    for t in TARGETS:
        runs = [(load_folds(f"results_screen_rerun/tl_gin_{t}.csv"),
                 load_folds(f"results_timp_benchmark_gin/timp_gin_{t}.csv")),
                (load_folds(fs.format("tl", t)), load_folds(fs.format("timp", t)))]
        if any(d is None for r in runs for d in r):
            print(f"  [skip {t}] missing results")
            continue
        pairs = [[(tp[f][0], tl[f][0]) for f in sorted(set(tl) & set(tp))] for tl, tp in runs]
        ps = [wilcoxon(*zip(*x)).pvalue for x in pairs + [pairs[0] + pairs[1]]]
        print(f"  {t[6:]}: " + "  ".join(f"{n}={p:.3f}" for n, p in zip(("p42", "p43", "pool"), ps)))


if __name__ == "__main__":
    run("gin")
    run("grt")
    per_target_seeds()
