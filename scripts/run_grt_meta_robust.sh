#!/usr/bin/env bash
# =============================================================================
# METADATA-DEGRADATION EXPERIMENT (paper Sec. "Sensitivity to Missing Metadata").
# Progressively zeroes the target's chromatographic metadata and re-measures GRT+TL.
# OUTCOME (null, all 10 targets): GRT barely degrades (mean R^2 0.70->0.68 at full
# removal) and converges to -- does NOT cross below -- the metadata-free GIN+TIMPANI
# reference. Interpretation: recorded metadata is largely redundant once fine-tuned,
# which is why TIMPANI matches GRT without it. (Earlier "overtake" hypothesis rejected.)
# -----------------------------------------------------------------------------
# GRT's edge assumes clean, complete chromatographic metadata, but RepoRT metadata
# is frequently missing/inconsistent. We fine-tune + evaluate GRT with an increasing
# fraction of the TARGET's condition features degraded (missing='zero' or corrupted=
# 'shuffle'), reusing the SAME clean pretrained mode checkpoints. GIN+TIMPANI (which
# never uses metadata) is a flat reference line: as degradation rises, GRT decays
# toward -- and past -- it, giving an honest "why not just use the metadata model?"
# answer: because you often can't trust the metadata.
#
# PREREQ: clean pretrained GRT mode checkpoints must exist
#   (baselines/stienstra2025/checkpoints/graphormer_pretrain_{rp,hilic}.pt) --
#   produced by scripts/run_grt_tl_full.sh. This script fine-tunes only (--skip_pretrain).
# The rate=0 clean baseline is already in baselines/results/stienstra2025_<target>.csv,
# so this sweeps rates 0.25..1.0. GRT is memory-heavy: ONE run per GPU -> shard by target.
#
#   bash scripts/run_grt_meta_robust.sh <GPU> [target ...]      # default 10 TL-difficult
#   RATES="0.25 0.5 0.75 1.0" MODES="zero" bash scripts/run_grt_meta_robust.sh 0 report0264 &
#   bash scripts/run_grt_meta_robust.sh 1 report0401 report0420 &
#
# Idempotent (skips existing per-target CSVs). Results -> baselines/results/stienstra2025_<mode><pct>_<target>.csv
# =============================================================================
set -uo pipefail
REPO="${TIMPANI_ROOT:-/data/yuhhong/TIMPANI}"
export PATH="${GNN_BIN:-/home/yuhhong/miniconda3/envs/gnn/bin}:$PATH"
cd "$REPO"

GPU="${1:-0}"; shift || true
TARGETS="${*:-report0027 report0183 report0185 report0180 report0262 report0263 report0264 report0382 report0401 report0420}"
RATES="${RATES:-0.25 0.5 0.75 1.0}"
MODES="${MODES:-zero}"                    # add 'shuffle' for a corrupted-metadata curve
RES=baselines/results; LOG=baselines/logs; mkdir -p "$RES" "$LOG"
CK_RP=baselines/stienstra2025/checkpoints/graphormer_pretrain_rp.pt
CK_HI=baselines/stienstra2025/checkpoints/graphormer_pretrain_hilic.pt
[ -f "$CK_RP" ] && [ -f "$CK_HI" ] || { echo "ERROR: clean GRT mode checkpoints missing; run scripts/run_grt_tl_full.sh first." >&2; exit 1; }

pct(){ python -c "print(int(round($1*100)))"; }
have(){ local f="$RES/stienstra2025_$1_$2.csv"; [ -f "$f" ] && [ "$(wc -l < "$f")" -ge 6 ]; }

echo "==================== GRT META-ROBUSTNESS (gpu $GPU) targets [$TARGETS] $(date) ===================="
for mode in $MODES; do
  for r in $RATES; do
    lab="${mode}$(pct "$r")"
    for t in $TARGETS; do
      if have "$lab" "$t"; then echo "[skip] $lab $t"; continue; fi
      echo "[grt-rob] $t $mode rate=$r $(date +%T)"
      python baselines/stienstra2025/run.py -t "$t" --skip_pretrain -s 42 --n_folds 5 --device "$GPU" \
        --degrade_meta_rate "$r" --degrade_meta_mode "$mode" \
        >> "$LOG/grtrob_${lab}_${t}.log" 2>&1 \
        && echo "   OK $lab $t" || echo "   FAIL $lab $t (see $LOG/grtrob_${lab}_${t}.log)"
    done
  done
done
echo "==================== GRT META-ROBUSTNESS DONE (gpu $GPU) $(date) ===================="
echo "Plot the decay curve vs the flat GIN+TIMPANI line (see plan: notebook/plot_meta_robust.py stub)."
