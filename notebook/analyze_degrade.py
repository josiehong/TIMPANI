#!/usr/bin/env python
"""Aggregate the metadata-degradation experiment: GRT+TL (metadata-aware) as target metadata is
progressively zeroed, vs the flat metadata-free GIN+TIMPANI line. Prints a rate x target table
(R2 and MedAE), the per-rate averages, the crossover rate, and saves a curve figure."""
import os, csv, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repository root
TGTS=["report0027","report0180","report0183","report0185","report0262",
      "report0263","report0264","report0382","report0401","report0420"]
RATES=[0.0,0.25,0.5,0.75,1.0]
def label(r): return "stienstra2025" if r==0 else f"stienstra2025_zero{int(round(r*100))}"
def load(path):
    d={}
    if not os.path.exists(path): return d
    for row in csv.DictReader(open(path)):
        d[(row["method"],row["target_dataset"])]=(float(row["R2_mean"]),float(row["MedAE_mean"]))
    return d
grt=load(f"{ROOT}/baselines/results/summary.csv")
gin=load(f"{ROOT}/results_timp_benchmark_gin/summary.csv")
ginR={t:gin.get(("timp_gin",t),(np.nan,np.nan))[0] for t in TGTS}
ginM={t:gin.get(("timp_gin",t),(np.nan,np.nan))[1] for t in TGTS}
gin_mean_R=np.nanmean(list(ginR.values())); gin_mean_M=np.nanmean(list(ginM.values()))

print("="*70); print("METADATA DEGRADATION (zero mode) — GRT+TL R2 by rate")
print(f"{'target':10s}"+"".join(f"  r={r:<4}" for r in RATES)+"   | GIN+TIMP(flat)")
curveR={r:[] for r in RATES}
for t in TGTS:
    cells=[grt.get((label(r),t),(np.nan,np.nan))[0] for r in RATES]
    for r,c in zip(RATES,cells):
        if not np.isnan(c): curveR[r].append(c)
    print(f"{t:10s}"+"".join(f"  {c:5.2f}" if not np.isnan(c) else "   -- " for c in cells)+f"   |  {ginR[t]:.2f}")
print("-"*70)
means={r:(np.mean(curveR[r]) if curveR[r] else np.nan) for r in RATES}
ns={r:len(curveR[r]) for r in RATES}
print(f"{'GRT mean':10s}"+"".join(f"  {means[r]:5.2f}" if not np.isnan(means[r]) else "   -- " for r in RATES)+f"   |  {gin_mean_R:.2f}")
print(f"{'(n cells)':10s}"+"".join(f"  {ns[r]:5d}" for r in RATES))
# crossover: first rate where GRT mean <= GIN+TIMP flat
cross=next((r for r in RATES if not np.isnan(means[r]) and means[r]<=gin_mean_R), None)
print(f"\nGIN+TIMPANI flat mean R2 = {gin_mean_R:.3f}")
print(f"crossover (GRT mean R2 <= GIN+TIMPANI): {'rate '+str(cross) if cross is not None else 'NONE — GRT stays above GIN+TIMPANI at all rates'}")
comp=len([1 for r in RATES for _ in curveR[r]]); tot=len(TGTS)*len(RATES)
print(f"cells complete: {comp}/{tot}")
# figure
fig,ax=plt.subplots(figsize=(4,3))
xs=[r for r in RATES if not np.isnan(means[r])]; ys=[means[r] for r in xs]
ax.plot(xs,ys,"o-",color="tomato",label="GRT+TL (metadata-aware)")
ax.axhline(gin_mean_R,ls="--",color="cornflowerblue",label="GIN+TIMPANI (metadata-free)")
ax.set_xlabel("fraction of target metadata removed"); ax.set_ylabel("mean $R^2$")
ax.legend(fontsize=7); ax.set_title("Metadata-degradation robustness",fontsize=9)
os.makedirs(f"{ROOT}/doc/figures", exist_ok=True)
fig.tight_layout(); fig.savefig(f"{ROOT}/doc/figures/degrade_curve.png",dpi=150)
print(f"\nsaved figure -> doc/figures/degrade_curve.png")
