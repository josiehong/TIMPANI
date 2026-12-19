#!/bin/bash
# External baselines (DNNpwa, MDC-ANN, MDL-TL, Graphormer-RT) on the ten TL-difficult targets.
# Run from the repository root:
#   bash baselines/run_all_baselines.sh
#
# Options (environment variables):
#   DEVICE_JU, DEVICE_WANG, DEVICE_LI, DEVICE_STIENSTRA   GPU per method (default: 0)
#   N_FOLDS (default 5), SEED (default 42), N_WORKERS for Mordred (default 8)
#
# Each method runs its targets in sequence (pre-training is cached after the first) and the
# four methods run concurrently. A target whose result CSV is complete is skipped; a partial
# one is deleted and rerun, because fold results are appended.
# Results: baselines/results/<method>_<target>.csv and summary.csv. Logs: baselines/logs/.
set -uo pipefail

DEVICE_JU=${DEVICE_JU:-0}
DEVICE_WANG=${DEVICE_WANG:-0}
DEVICE_LI=${DEVICE_LI:-0}
DEVICE_STIENSTRA=${DEVICE_STIENSTRA:-0}
N_FOLDS=${N_FOLDS:-5}
SEED=${SEED:-42}
NW=${N_WORKERS:-8}
TARGETS="report0027 report0183 report0185 report0180 report0262 report0263 report0264
         report0382 report0401 report0420"
RES=baselines/results
LOG=baselines/logs
GRT_CKPT=baselines/stienstra2025/checkpoints/graphormer_pretrain
mkdir -p "$RES" "$LOG"

# true if <method> has all folds for <target>; otherwise delete a partial file
done_or_reset() {
  local f="$RES/$1_$2.csv"
  if [ -f "$f" ] && [ "$(wc -l < "$f")" -gt "$N_FOLDS" ]; then return 0; fi
  rm -f "$f"
  return 1
}

# run_method <method> <gpu>
run_method() {
  local m=$1 gpu=$2 t extra
  for t in $TARGETS; do
    if done_or_reset "$m" "$t"; then echo "[$m] $t done, skipping"; continue; fi
    extra=""
    if [ "$m" = stienstra2025 ] && [ -f "${GRT_CKPT}_rp.pt" ] && [ -f "${GRT_CKPT}_hilic.pt" ]; then
      extra="--skip_pretrain"
    fi
    echo "[$m] $t on GPU $gpu $(date +%T)"
    python "baselines/$m/run.py" -t "$t" --n_folds "$N_FOLDS" -s "$SEED" --device "$gpu" $extra \
      >> "$LOG/${m}_$t.log" 2>&1 || echo "[$m] $t FAILED, see $LOG/${m}_$t.log"
  done
}

echo "== Preprocessing (Mordred and MACCS on CPU)"
python baselines/ju2021/preprocess.py --datasets SMRT $TARGETS --n_workers "$NW" \
  > "$LOG/preprocess_ju2021.log" 2>&1 \
  || { echo "ju2021 preprocessing failed, see $LOG/preprocess_ju2021.log"; exit 1; }
# wang2023: SMRT first, since it fixes the descriptor columns the targets are aligned to.
# MG embeddings come later, inside wang2023/run.py, after its GNN is pre-trained.
python baselines/wang2023/preprocess.py --datasets SMRT --no_mg --n_workers "$NW" \
  > "$LOG/preprocess_wang2023.log" 2>&1 \
  && python baselines/wang2023/preprocess.py --datasets $TARGETS --no_mg --n_workers "$NW" \
       --align_to baselines/wang2023/data/SMRT_wang2023.npz >> "$LOG/preprocess_wang2023.log" 2>&1 \
  || { echo "wang2023 preprocessing failed, see $LOG/preprocess_wang2023.log"; exit 1; }

echo "== Training and evaluation"
run_method ju2021 "$DEVICE_JU" &
run_method wang2023 "$DEVICE_WANG" &
run_method li2025 "$DEVICE_LI" &
run_method stienstra2025 "$DEVICE_STIENSTRA" &
wait

echo "== Done. Results in $RES/summary.csv"
