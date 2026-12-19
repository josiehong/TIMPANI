#!/bin/bash
# Loss landscapes (lower-loss basin figure and appendix): seed-42 GIN TIMPANI checkpoints for
# the landscape targets, then the figures. A target whose checkpoint exists is skipped.
#   bash scripts/run_loss_landscape.sh [gpu]
set -uo pipefail
GPU="${1:-0}"
LOG=baselines/logs
mkdir -p "$LOG"
TP="--strategy timpani --align both --align_meta_batch 4 --meta_steps 4000 --k_support 16
    --k_query 16 --max_per_ds 100 --finetune_freeze_encoder
    --pool_exclusion results_screen/pool_exclusion_mode.json"

for t in report0183 report0185 report0264 report0027 report0401; do
  [ -f "checkpoints_timp/timp_align_${t}_gin_s42_fold0.pt" ] && continue
  echo "$t $(date +%T)"
  python scripts/run_timp.py -t "$t" -s 42 --n_folds 5 --device "$GPU" --backbone gin $TP \
    --method_label llckpt --results_dir results_landscape_ckpt >> "$LOG/llckpt_$t.log" 2>&1 \
    || echo "$t FAILED, see $LOG/llckpt_$t.log"
done
LL_DEVICE=cpu python notebook/plot_loss_landscape.py
