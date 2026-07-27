#!/bin/bash
# Full external-baseline run for Table 5 (tab:baselines_full): extend DNNpwa (ju2021),
# MDC-ANN (wang2023), and MDL-TL (li2025) to ALL 10 TL-difficult datasets, 5-fold CV, seed 42.
# Graphormer-RT (stienstra2025) is already complete (baselines/results/summary.csv).
#
# Idempotent: skips any (method,target) whose per-fold CSV already holds >=5 fold rows, so the
# job can be re-launched after an interruption. Results -> baselines/results/{method}_{target}.csv.
# Pretraining is cached on each baseline's first target, so every baseline loops its targets
# SEQUENTIALLY; different baselines run concurrently on GPUs 0 and 1.
set -uo pipefail
cd /data/yuhhong/TIMPANI
export PATH=/home/yuhhong/miniconda3/envs/gnn/bin:$PATH
LOG=baselines/logs; mkdir -p "$LOG" baselines/results
NW=14

HILIC="report0027 report0183 report0185"
RP="report0180 report0262 report0263 report0264 report0382 report0401 report0420"
ALL="$HILIC $RP"

have() { local f="baselines/results/$1_$2.csv"; [ -f "$f" ] && [ "$(wc -l < "$f")" -ge 5 ]; }

run_loop() {  # $1=method  $2=gpu  rest via $ALL ; sequential so pretrain caches once
  local m="$1" gpu="$2" t
  for t in $ALL; do
    if have "$m" "$t"; then echo "[$m] $t already done -> skip"; continue; fi
    echo "[$m] $t on gpu$gpu start $(date +%H:%M:%S)"
    if python baselines/$m/run.py -t "$t" --n_folds 5 -s 42 --device "$gpu" >> "$LOG/${m}_${t}.log" 2>&1; then
      echo "[$m] $t OK $(date +%H:%M:%S)"
    else
      echo "[$m] $t FAIL (see $LOG/${m}_${t}.log)"
    fi
  done
}

echo "==================== phase 1: preprocessing (Mordred, CPU) $(date) ===================="
echo "[pp] ju2021 SMRT + 10 targets"
python baselines/ju2021/preprocess.py --datasets SMRT $ALL --n_workers $NW > "$LOG/pp_ju.log" 2>&1 \
  && echo "[pp] ju2021 done $(date)" || { echo "[pp] ju2021 FAILED"; tail -15 "$LOG/pp_ju.log"; }
echo "[pp] wang2023 SMRT (reference columns) then targets aligned"
python baselines/wang2023/preprocess.py --datasets SMRT --no_mg --n_workers $NW > "$LOG/pp_wang.log" 2>&1 \
  && python baselines/wang2023/preprocess.py --datasets $ALL \
       --align_to baselines/wang2023/data/SMRT_wang2023.npz --no_mg --n_workers $NW >> "$LOG/pp_wang.log" 2>&1 \
  && echo "[pp] wang2023 done $(date)" || { echo "[pp] wang2023 FAILED"; tail -15 "$LOG/pp_wang.log"; }

echo "==================== phase 2: model runs (GPU 0/1) $(date) ===================="
# ju2021 -> gpu0, wang2023 -> gpu1 concurrently; then li2025 -> gpu0.
run_loop ju2021   0 &
run_loop wang2023 1 &
wait
run_loop li2025   0

echo "==================== DONE $(date) ===================="
echo "Per-target CSVs in baselines/results/. Aggregate with the collector afterwards."
