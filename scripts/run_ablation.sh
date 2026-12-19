#!/usr/bin/env bash
# Component ablation (Ablation Study and its per-target appendix table): Pool, +Anchor and +Align
# (= TIMPANI) on the ten TL-difficult targets, seeds 42-44, GIN. Complete results are skipped.
#   bash scripts/run_ablation.sh [gpu]
# Results: results_gin_batch/{pool,anchor,align}_s<seed>_<t>.csv; analyze with
# notebook/analyze_ablation10.py.
set -uo pipefail
GPU="${1:-0}"
OUT=results_gin_batch
LOG=baselines/logs
mkdir -p "$OUT" "$LOG"
T10="report0027 report0183 report0185 report0180 report0262 report0263 report0264
     report0382 report0401 report0420"
TP="--strategy timpani --align_meta_batch 4 --meta_steps 4000 --k_support 16 --k_query 16
    --max_per_ds 100 --finetune_freeze_encoder --pool_exclusion results_screen/pool_exclusion_mode.json"

# rung <label> <target> <seed> [run_timp.py args ...]
rung() {
  local label=$1 t=$2 seed=$3 f="$OUT/$1_$2.csv"
  shift 3
  if [ -f "$f" ] && [ "$(wc -l < "$f")" -ge 6 ]; then return; fi
  rm -f "$f"
  echo "$label $t $(date +%T)"
  python scripts/run_timp.py -t "$t" -s "$seed" --n_folds 5 --device "$GPU" --backbone gin $TP \
    --method_label "$label" --results_dir "$OUT" "$@" >> "$LOG/ablation_${label}_$t.log" 2>&1 \
    || echo "$label $t FAILED, see $LOG/ablation_${label}_$t.log"
}

for s in 42 43 44; do
  for t in $T10; do
    rung "pool_s$s" "$t" "$s" --no_target_anchor --align none
    rung "anchor_s$s" "$t" "$s" --align none
    rung "align_s$s" "$t" "$s" --align both
  done
done
