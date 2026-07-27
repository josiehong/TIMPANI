#!/usr/bin/env bash
# TIMPANI hyperparameter ablation on report0183 (GIN), one-factor-at-a-time from the benchmark
# config (meta_steps=4000, align=both, k_support=k_query=16). Axes: meta_steps, align, k.
# NOTE: single-run per config -> ~+-0.05 GPU non-determinism; treat >~0.05 gains as candidates to
# re-verify with extra seeds before adopting. Runs concurrently with GRT (GIN is light).
set -o pipefail
cd /data/yuhhong/TIMPANI
export PATH=/home/yuhhong/miniconda3/envs/gnn/bin:$PATH
LOG=baselines/logs/ablation_0183.log
OUT=results_ablation_0183
mkdir -p "$OUT"
EXCL=results_screen/pool_exclusion_mode.json

run_one() {  # <label> <meta_steps> <align> <k> <device>
  echo "[$(date +%F_%T)] $1 (meta=$2 align=$3 k=$4) gpu$5" >>"$LOG"
  python scripts/run_timp.py -t report0183 -s 42 --n_folds 5 --device "$5" \
    --backbone gin --strategy timpani --align "$3" --align_meta_batch 4 --meta_steps "$2" \
    --k_support "$4" --k_query "$4" --max_per_ds 100 --finetune_freeze_encoder \
    --pool_exclusion "$EXCL" --method_label "$1" --results_dir "$OUT" \
    >> "baselines/logs/abl0183_$1.log" 2>&1 \
    && echo "  OK $1" >>"$LOG" || echo "  FAIL $1" >>"$LOG"
}

# queue 0 (gpu0) and queue 1 (gpu1): each line = label meta align k
q0() {
  run_one meta8000  8000 both 16 0
  run_one baseline  4000 both 16 0
  run_one meta1000  1000 both 16 0
  run_one alignmol  4000 mol  16 0
}
q1() {
  run_one k32       4000 both 32 1
  run_one alignnone 4000 none 16 1
  run_one k24       4000 both 24 1
  run_one meta2000  2000 both 16 1
  run_one k8        4000 both  8 1
}

echo "[$(date +%F_%T)] ablation_0183 start (9 configs: meta_steps x align x k)" >>"$LOG"
q0 &
q1 &
wait
echo "[$(date +%F_%T)] ablation_0183 done -> $OUT/summary.csv" >>"$LOG"
