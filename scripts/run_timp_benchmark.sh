#!/usr/bin/env bash
# TIMPANI (target-anchored meta-init + frozen-encoder Stage-2) on the 14 benchmark targets —
# 10 TL-difficult + 4 TL-easy (post-audit set). Mode-matched pool.
# Per-target near-duplicate datasets are excluded from the pool via results_screen/pool_exclusion.json
# (on top of the config's hold-out of ALL 14 targets). The exclusion is backbone-independent (it is
# computed on 2D SMILES + RT correlation), so both backbones use the SAME pool.
#
# Backbone (first arg, default gin):
#   gin  — metadata-free GNN; SC/TL baselines are in results_screen/ (TL upstream = METLIN-SMRT)
#   grt  — Graphormer-RT (metadata); TL baseline is pool-based (run separately), needs a GPU
# This script runs the TIMPANI arm only. Round-robins targets across the given GPUs (one sequential
# queue per GPU); results go to results_timp_benchmark_<backbone>/.
#   bash scripts/run_timp_benchmark.sh gin 0 1 2   # GIN track, 3 GPUs
#   bash scripts/run_timp_benchmark.sh grt 0 1 2   # GRT track, same 14 targets/pool
#   bash scripts/run_timp_benchmark.sh 0 1 2       # backbone omitted -> gin (back-compat)
set -uo pipefail

BACKBONE=gin
if [[ "${1:-}" == "gin" || "${1:-}" == "grt" ]]; then BACKBONE="$1"; shift; fi
if [ $# -gt 0 ]; then GPUS=("$@"); else GPUS=(0 1 2); fi

# HILIC first (3) then RP (11); round-robin spreads the 3 HILIC across the first GPUs.
HILIC=(report0027 report0183 report0185)
# 0432/0435 dropped: <100 compounds after non-eluting removal (fail the preprocessing threshold)
RP_DIFF=(report0262 report0263 report0264 report0382 report0401 report0402 report0420)
RP_EASY=(report0327 report0390 report0391 report0397)
TARGETS=("${HILIC[@]}" "${RP_DIFF[@]}" "${RP_EASY[@]}")

OUT="results_timp_benchmark_${BACKBONE}"
EXCL=results_screen/pool_exclusion_mode.json   # per-mode matched pool (shared with the GRT baseline)
LOGDIR=baselines/logs
mkdir -p "$LOGDIR" "$OUT"

run_one() {  # <target> <device>
  python scripts/run_timp.py -t "$1" -s 42 --n_folds 5 --device "$2" \
    --backbone "$BACKBONE" --strategy timpani \
    --align both --align_meta_batch 4 --meta_steps 4000 --k_support 16 --k_query 16 \
    --max_per_ds 100 --finetune_freeze_encoder \
    --pool_exclusion "$EXCL" \
    --results_dir "$OUT" >> "$LOGDIR/timp_${BACKBONE}_${1}.log" 2>&1
}

run_queue() {  # <device> <target...>  — sequential within one GPU
  local D="$1"; shift
  for T in "$@"; do
    echo "[gpu $D] START $T $(date +%T)"
    if run_one "$T" "$D"; then echo "[gpu $D] OK   $T $(date +%T)"
    else echo "[gpu $D] FAIL $T — see $LOGDIR/timp_${BACKBONE}_${T}.log"; tail -20 "$LOGDIR/timp_${BACKBONE}_${T}.log"; fi
  done
}

NG=${#GPUS[@]}
declare -a Q
for i in "${!TARGETS[@]}"; do            # round-robin targets onto GPU slots
  gi=$(( i % NG ))
  Q[$gi]="${Q[$gi]:-} ${TARGETS[$i]}"
done
echo "=== TIMPANI (${BACKBONE}) benchmark: ${#TARGETS[@]} targets on GPUs ${GPUS[*]} ==="
for gi in "${!GPUS[@]}"; do
  echo "  gpu ${GPUS[$gi]} <-${Q[$gi]}"
  run_queue "${GPUS[$gi]}" ${Q[$gi]} &   # unquoted: word-split the queue's targets
done
wait
echo "=== DONE. Results in $OUT/ (per-target CSV + summary.csv), logs in $LOGDIR/timp_${BACKBONE}_*.log ==="
