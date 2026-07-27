#!/bin/bash
# Consistent GRT+TL (conventional transfer learning on Graphormer-RT) on all 10 TL-difficult
# datasets, seed 42, 5-fold CV, for Table 2 + the GRT significance test (review Q1).
#
# Pretrains TWO shared mode models (RP, HILIC) once, each on the mode-matched RepoRT pool with
# ALL same-mode targets + near-duplicates excluded (results_screen/pool_exclusion_mode.json),
# then fine-tunes every target from its mode checkpoint. The first target pretrains both models;
# the rest reuse them via --skip_pretrain. Per-fold results -> baselines/results/stienstra2025_*.csv.
#
# Old stienstra CSVs are backed up and cleared first (save_fold_result appends, so a re-run must
# start clean). Runs on ONE GPU (GRT pretrain is memory-heavy); pass the id as $1 (default 0).
set -uo pipefail
cd /data/yuhhong/TIMPANI
export PATH=/home/yuhhong/miniconda3/envs/gnn/bin:$PATH
GPU="${1:-0}"
LOG=baselines/logs; mkdir -p "$LOG"
BK="baselines/results/_stienstra_prev_$(ls baselines/results/stienstra2025_report0185.csv >/dev/null 2>&1 && echo old)"

HILIC="report0027 report0183 report0185"
RP="report0180 report0262 report0263 report0264 report0382 report0401 report0420"

echo "==================== GRT+TL full re-run $(date) (gpu$GPU) ===================="
# back up + clear old stienstra per-target CSVs (keep summary out of the way too)
mkdir -p "$BK" 2>/dev/null
mv baselines/results/stienstra2025_*.csv "$BK"/ 2>/dev/null && echo "backed up old stienstra CSVs to $BK"

FIRST=1
for t in $HILIC $RP; do
  if [ "$FIRST" = "1" ]; then
    echo "[grt-tl] $t : pretrain RP+HILIC mode models, then fine-tune  $(date +%H:%M:%S)"
    python baselines/stienstra2025/run.py -t "$t" -s 42 --n_folds 5 --device "$GPU" \
      >> "$LOG/grttl_${t}.log" 2>&1 && echo "[grt-tl] $t OK" || echo "[grt-tl] $t FAIL"
    FIRST=0
  else
    echo "[grt-tl] $t : fine-tune (skip_pretrain)  $(date +%H:%M:%S)"
    python baselines/stienstra2025/run.py -t "$t" --skip_pretrain -s 42 --n_folds 5 --device "$GPU" \
      >> "$LOG/grttl_${t}.log" 2>&1 && echo "[grt-tl] $t OK" || echo "[grt-tl] $t FAIL"
  fi
done
echo "==================== GRT+TL DONE $(date) ===================="
ls baselines/results/stienstra2025_*.csv | wc -l
