#!/bin/bash
# Regenerate CANONICAL seed-42 GIN TIMPANI checkpoints for the loss-landscape targets, then
# rebuild the landscape figures. The seeded naming (timp_align_<t>_gin_s42_fold0.pt) is now
# collision-proof, so these stay stable. Waits for a GPU to free (batch/repcv to finish), then
# runs there. Skips any target whose seed-42 checkpoint already exists (e.g. 0401 from the batch).
set -uo pipefail
cd /data/yuhhong/TIMPANI
export PATH=/home/yuhhong/miniconda3/envs/gnn/bin:$PATH
LOG=baselines/logs
EXCL=results_screen/pool_exclusion_mode.json
TP="--align_meta_batch 4 --meta_steps 4000 --k_support 16 --k_query 16 --max_per_ds 100 --finetune_freeze_encoder --pool_exclusion $EXCL"
TARGETS="report0183 report0185 report0264 report0027 report0401"

# wait until a GPU frees (either orchestrator finishes)
while true; do
  if ! pgrep -f run_gin_batch   >/dev/null 2>&1; then GPU=0; break; fi
  if ! pgrep -f run_repcv_full >/dev/null 2>&1; then GPU=1; break; fi
  sleep 120
done
echo "[ll-ckpt] GPU $GPU free; starting $(date)"

for t in $TARGETS; do
  f="checkpoints_timp/timp_align_${t}_gin_s42_fold0.pt"
  if [ -f "$f" ]; then echo "[ll-ckpt] $t seed-42 ckpt exists, skip"; continue; fi
  echo "[ll-ckpt] $t $(date +%T)"
  python scripts/run_timp.py -t "$t" -s 42 --n_folds 5 --device "$GPU" --backbone gin \
    --strategy timpani --align both $TP --method_label "llckpt" --results_dir results_landscape_ckpt \
    >> "$LOG/llckpt_${t}.log" 2>&1 && echo "[ll-ckpt] $t OK $(date +%T)" || echo "[ll-ckpt] $t FAIL"
done

echo "[ll-ckpt] regenerating landscape figures $(date)"
LL_DEVICE=cpu python notebook/plot_loss_landscape.py >> "$LOG/llckpt_regen.log" 2>&1
grep -E "center losses|->" "$LOG/llckpt_regen.log" | tail -8
echo "[ll-ckpt] DONE $(date)"
