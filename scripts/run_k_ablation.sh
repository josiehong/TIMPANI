#!/usr/bin/env bash
# k (support/query episode size) ablation for TIMPANI. Sweeps k over {8,16,24,32} and measures
# 5-fold R^2 on a representative subset (2 HILIC + 2 RP difficult targets). Larger k = richer
# per-task episodes but fewer/larger-only usable tasks (RP 249->74, HILIC 63->7 across the sweep);
# this measures the NET effect on R^2.
#
# For each k it (a) regenerates the condition-rule pool exclusion with min_mols=2k (so small
# same-condition replicates are caught at small k), and (b) uses an isolated --meta_dir so meta-inits
# from one k never leak into another. Runs the TIMPANI arm only.
#   bash scripts/run_k_ablation.sh [gin|grt] [gpu...]     # default: gin, GPUs 0 1 2
set -uo pipefail

BACKBONE=gin
if [[ "${1:-}" == "gin" || "${1:-}" == "grt" ]]; then BACKBONE="$1"; shift; fi
if [ $# -gt 0 ]; then GPUS=("$@"); else GPUS=(0 1 2); fi

KS=(8 16 24 32)
TARGETS=(report0027 report0183 report0264 report0401)   # 2 HILIC + 2 RP (TL-difficult)
OUT=results_ablation_k
LOGDIR=baselines/logs
mkdir -p "$OUT" "$LOGDIR"

echo "=== regenerating condition-rule exclusion per k ==="
for k in "${KS[@]}"; do
  python scripts/compute_pool_exclusion.py --min_mols $((2 * k)) \
    --out "$OUT/excl_target_k${k}.json" --out_mode "$OUT/excl_mode_k${k}.json" \
    >> "$LOGDIR/kablation_excl.log" 2>&1 \
    && echo "  k=${k}: $OUT/excl_mode_k${k}.json" || { echo "  k=${k}: FAILED"; tail -5 "$LOGDIR/kablation_excl.log"; }
done

run_one() {  # <target> <k> <device>
  python scripts/run_timp.py -t "$1" -s 42 --n_folds 5 --device "$3" \
    --backbone "$BACKBONE" --strategy timpani \
    --align both --align_meta_batch 4 --meta_steps 4000 --k_support "$2" --k_query "$2" \
    --max_per_ds 100 --finetune_freeze_encoder \
    --pool_exclusion "$OUT/excl_mode_k${2}.json" \
    --meta_dir "$OUT/ckpt_${BACKBONE}_k${2}" \
    --results_dir "$OUT" --method_label "timp_${BACKBONE}_k${2}" \
    >> "$LOGDIR/kablation_${BACKBONE}_${1}_k${2}.log" 2>&1
}

# build the (target,k) job list, round-robin across GPUs (sequential per GPU)
JOBS=()
for t in "${TARGETS[@]}"; do for k in "${KS[@]}"; do JOBS+=("${t}:${k}"); done; done
NG=${#GPUS[@]}
declare -a Q
for i in "${!JOBS[@]}"; do Q[$((i % NG))]="${Q[$((i % NG))]:-} ${JOBS[$i]}"; done

run_queue() {  # <device> <job...>
  local D="$1"; shift
  for J in "$@"; do
    local T="${J%%:*}" K="${J##*:}"
    echo "[gpu $D] START $T k=$K $(date +%T)"
    if run_one "$T" "$K" "$D"; then echo "[gpu $D] OK   $T k=$K $(date +%T)"
    else echo "[gpu $D] FAIL $T k=$K — see $LOGDIR/kablation_${BACKBONE}_${T}_k${K}.log"; fi
  done
}

echo "=== TIMPANI (${BACKBONE}) k-ablation: ${#JOBS[@]} runs on GPUs ${GPUS[*]} ==="
for gi in "${!GPUS[@]}"; do
  echo "  gpu ${GPUS[$gi]} <-${Q[$gi]}"
  run_queue "${GPUS[$gi]}" ${Q[$gi]} &
done
wait
echo "=== DONE. Per-(target,k) CSVs + summary in $OUT/; compare R2 across k (method label timp_${BACKBONE}_k<k>). ==="
