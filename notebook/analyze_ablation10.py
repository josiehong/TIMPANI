#!/usr/bin/env python
"""10-target component ablation + paired significance on the alignment step.
Reads pool_s{seed}/anchor_s{seed}/align_s{seed} rungs (results_gin_batch/summary.csv), averages
over seeds 42/43/44, and tests +alignment vs pool and vs +anchoring (paired Wilcoxon)."""
import csv, os, numpy as np
from scipy.stats import wilcoxon
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
TGTS=["report0027","report0180","report0183","report0185","report0262",
      "report0263","report0264","report0382","report0401","report0420"]
SEEDS=[42,43,44]
R={}
for row in csv.DictReader(open(f"{ROOT}/results_gin_batch/summary.csv")):
    R[(row["method"],row["target_dataset"])]=float(row["R2_mean"])
def rung(name,t,s): return R.get((f"{name}_s{s}",t))
def mean_over_seeds(name,t):
    vs=[rung(name,t,s) for s in SEEDS]; vs=[v for v in vs if v is not None]
    return np.mean(vs) if vs else None
print(f"{'target':10s} {'pool':>6s} {'+anchor':>8s} {'+align':>7s} | {'al-pool':>8s} {'al-anch':>8s}   (mean over 3 seeds)")
rows=[]
for t in TGTS:
    p,a,al=mean_over_seeds("pool",t),mean_over_seeds("anchor",t),mean_over_seeds("align",t)
    if None in (p,a,al): print(f"{t:10s}  INCOMPLETE  pool={p} anchor={a} align={al}"); continue
    print(f"{t:10s} {p:6.3f} {a:8.3f} {al:7.3f} | {al-p:+8.3f} {al-a:+8.3f}")
    rows.append((t,p,a,al))
if len(rows)==10:
    P=np.array([r[1] for r in rows]); A=np.array([r[2] for r in rows]); AL=np.array([r[3] for r in rows])
    print(f"\nmeans over 10 targets: pool={P.mean():.3f}  +anchor={A.mean():.3f}  +align={AL.mean():.3f}")
    print(f"alignment step vs POOL   : mean d={ (AL-P).mean():+.3f}, Wilcoxon p={wilcoxon(AL,P)[1]:.4f} (n=10, 3-seed means)")
    print(f"alignment step vs +ANCHOR: mean d={ (AL-A).mean():+.3f}, Wilcoxon p={wilcoxon(AL,A)[1]:.4f} (n=10)")
    print(f"anchor step   vs POOL    : mean d={ (A-P).mean():+.3f}, Wilcoxon p={wilcoxon(A,P)[1]:.4f} (n=10)  [expect ~ns]")
    # per-(target,seed) for more power
    ps,als,ans=[],[],[]
    for t in TGTS:
        for s in SEEDS:
            p,a,al=rung("pool",t,s),rung("anchor",t,s),rung("align",t,s)
            if None not in (p,a,al): ps.append(p); ans.append(a); als.append(al)
    ps,als,ans=np.array(ps),np.array(als),np.array(ans)
    print(f"\nper-(target,seed) n={len(ps)}: align vs pool p={wilcoxon(als,ps)[1]:.4f}; align vs anchor p={wilcoxon(als,ans)[1]:.4f}")
else:
    print(f"\n[incomplete: {len(rows)}/10 targets have all three rungs]")
