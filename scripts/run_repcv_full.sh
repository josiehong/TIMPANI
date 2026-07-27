#!/usr/bin/env bash
# =============================================================================
# REPEATED CROSS-VALIDATION for per-dataset statistical power (GIN)
# -----------------------------------------------------------------------------
# 5-fold CV gives only n=5 paired points/dataset, which caps the two-sided
# Wilcoxon at p>=0.06 -- so the large per-dataset TIMPANI-vs-TL effects (0183,
# 0264, 0420) are visible but never individually significant. Repeating CV over
# many seeds pools S x 5 folds paired points/dataset; with S>=6 the large-effect
# datasets clear per-dataset p<0.05 and the aggregate tightens well below 0.02.
#
# Self-contained: runs TL(SMRT) + TIMPANI for every seed into results_repcv_full/,
# so it needs nothing copied from the original server. run_timp.py already puts the
# seed in every checkpoint name, so the isolated --meta_dir never collides.
#
#   bash scripts/run_repcv_full.sh <GPU> [seed ...]     # default seeds 42..47 (6 -> 30 pts/dataset)
# Shard across GPUs by giving each a disjoint seed list:
#   bash scripts/run_repcv_full.sh 0 42 43 44 &
#   bash scripts/run_repcv_full.sh 1 45 46 47 &
#
# Idempotent; results -> results_repcv_full/.  Analyze with significance_tests.py
# (point it at results_repcv_full; see the plan doc).
# =============================================================================
set -uo pipefail
REPO="${TIMPANI_ROOT:-/data/yuhhong/TIMPANI}"
export PATH="${GNN_BIN:-/home/yuhhong/miniconda3/envs/gnn/bin}:$PATH"
cd "$REPO"

GPU="${1:-0}"; shift || true
SEEDS="${*:-42 43 44 45 46 47}"
OUT=results_repcv_full; CK="$OUT/ckpt"; LOG=baselines/logs
mkdir -p "$OUT" "$CK" "$LOG"
EXCL=results_screen/pool_exclusion_mode.json
TP="--align both --align_meta_batch 4 --meta_steps 4000 --k_support 16 --k_query 16 --max_per_ds 100 --finetune_freeze_encoder --pool_exclusion $EXCL"
T10="report0027 report0183 report0185 report0180 report0262 report0263 report0264 report0382 report0401 report0420"
have(){ local f="$OUT/$1_$2.csv"; [ -f "$f" ] && [ "$(wc -l < "$f")" -ge 6 ]; }

echo "==================== REPEATED CV FULL (gpu $GPU) seeds [$SEEDS] $(date) ===================="
for s in $SEEDS; do
  for t in $T10; do
    if ! have "tl_s$s" "$t"; then
      echo "[rc] tl   $t s$s $(date +%T)"
      python scripts/run_timp.py -t "$t" -s "$s" --n_folds 5 --device "$GPU" --backbone gin \
        --strategy tl --upstream smrt --finetune_epochs 500 --meta_dir "$CK" \
        --method_label "tl_s$s" --results_dir "$OUT" >> "$LOG/rcf_tl_${t}_s$s.log" 2>&1 \
        && echo "   OK tl $t s$s" || echo "   FAIL tl $t s$s"
    fi
    if ! have "timp_s$s" "$t"; then
      echo "[rc] timp $t s$s $(date +%T)"
      python scripts/run_timp.py -t "$t" -s "$s" --n_folds 5 --device "$GPU" --backbone gin \
        --strategy timpani $TP --meta_dir "$CK" \
        --method_label "timp_s$s" --results_dir "$OUT" >> "$LOG/rcf_tp_${t}_s$s.log" 2>&1 \
        && echo "   OK timp $t s$s" || echo "   FAIL timp $t s$s"
    fi
  done
done
echo "==================== REPCV FULL DONE (gpu $GPU) $(date) ===================="
