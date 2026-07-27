#!/bin/bash
# GIN experiment batch (review response), all on one GPU (default 0). Idempotent: skips any
# (label,target) whose per-fold CSV already holds >=5 folds. Results -> results_gin_batch/
# (ablation + Table-1 ladder) and results_dataeff_big/ (0382/0185 data efficiency).
#
#   A. Table-1 ladder: pool-TL (target-agnostic pool pretrain + fine-tune) on all 10, seed 42.
#   B. Multi-target ablation: full ladder (TL -> pool -> +anchor -> +align) on 4 targets
#      (0183,0027 HILIC; 0264,0401 RP), seeds 42/43/44.
#   C. Data efficiency on 0382 (RP, ~386) and 0185 (HILIC, ~145): SC/TL/TIMPANI vs train size.
set -uo pipefail
cd /data/yuhhong/TIMPANI
export PATH=/home/yuhhong/miniconda3/envs/gnn/bin:$PATH
GPU="${1:-0}"
LOG=baselines/logs; mkdir -p "$LOG"
EXCL=results_screen/pool_exclusion_mode.json
AOUT=results_gin_batch; DOUT=results_dataeff_big; mkdir -p "$AOUT" "$DOUT"
TP="--align_meta_batch 4 --meta_steps 4000 --k_support 16 --k_query 16 --max_per_ds 100 --finetune_freeze_encoder --pool_exclusion $EXCL"

have() { local f="$1/$2_$3.csv"; [ -f "$f" ] && [ "$(wc -l < "$f")" -ge 6 ]; }   # header + 5 folds

# ---- ladder rungs (results_dir, label, target, seed) ----
r_tl()     { have "$1" "$2" "$3" && return; python scripts/run_timp.py -t "$3" -s "$4" --n_folds 5 --device "$GPU" --backbone gin --strategy tl --upstream smrt --finetune_epochs 500 --method_label "$2" --results_dir "$1" >> "$LOG/gb_$2_$3.log" 2>&1; }
r_pool()   { have "$1" "$2" "$3" && return; python scripts/run_timp.py -t "$3" -s "$4" --n_folds 5 --device "$GPU" --backbone gin --strategy timpani --no_target_anchor --align none $TP --method_label "$2" --results_dir "$1" >> "$LOG/gb_$2_$3.log" 2>&1; }
r_anchor() { have "$1" "$2" "$3" && return; python scripts/run_timp.py -t "$3" -s "$4" --n_folds 5 --device "$GPU" --backbone gin --strategy timpani --align none $TP --method_label "$2" --results_dir "$1" >> "$LOG/gb_$2_$3.log" 2>&1; }
r_align()  { have "$1" "$2" "$3" && return; python scripts/run_timp.py -t "$3" -s "$4" --n_folds 5 --device "$GPU" --backbone gin --strategy timpani --align both $TP --method_label "$2" --results_dir "$1" >> "$LOG/gb_$2_$3.log" 2>&1; }

ALL10="report0027 report0183 report0185 report0180 report0262 report0263 report0264 report0382 report0401 report0420"
ABL="report0183 report0027 report0264 report0401"

echo "==================== A. Table-1 pool-TL ladder (all 10, seed 42) $(date) ===================="
for t in $ALL10; do echo "[A] pool-TL $t $(date +%T)"; r_pool "$AOUT" "poolTL_s42" "$t" 42; done

echo "==================== B. Multi-target ablation (4 targets x 3 seeds) $(date) ===================="
for t in $ABL; do for s in 42 43 44; do
  echo "[B] $t seed$s $(date +%T)"
  r_tl "$AOUT" "tl_s$s" "$t" "$s"
  r_pool "$AOUT" "pool_s$s" "$t" "$s"
  r_anchor "$AOUT" "anchor_s$s" "$t" "$s"
  r_align "$AOUT" "align_s$s" "$t" "$s"
done; done

echo "==================== C. Data efficiency (0382, 0185) $(date) ===================="
de(){ local T="$1" N="$2" L="$3"
  have "$DOUT" "sc_${T}_n$L" "$T" || python scripts/run_timp.py -t "$T" -s 42 --n_folds 5 --device "$GPU" --backbone gin --strategy scratch --finetune_epochs 500 --subsample_n "$N" --method_label "sc_${T}_n$L" --results_dir "$DOUT" >> "$LOG/deb_sc_${T}_$L.log" 2>&1
  have "$DOUT" "tl_${T}_n$L" "$T" || python scripts/run_timp.py -t "$T" -s 42 --n_folds 5 --device "$GPU" --backbone gin --strategy tl --upstream smrt --finetune_epochs 500 --subsample_n "$N" --method_label "tl_${T}_n$L" --results_dir "$DOUT" >> "$LOG/deb_tl_${T}_$L.log" 2>&1
  have "$DOUT" "tp_${T}_n$L" "$T" || python scripts/run_timp.py -t "$T" -s 42 --n_folds 5 --device "$GPU" --backbone gin --strategy timpani --align both $TP --subsample_n "$N" --method_label "tp_${T}_n$L" --results_dir "$DOUT" >> "$LOG/deb_tp_${T}_$L.log" 2>&1
  echo "[C] $T size $L done $(date +%T)"; }
for pair in "report0382:40:40" "report0382:80:80" "report0382:120:120" "report0382:200:200" "report0382:300:300" "report0382:0:386" \
            "report0185:40:40" "report0185:80:80" "report0185:120:120" "report0185:0:145"; do
  IFS=: read -r T N L <<< "$pair"; de "$T" "$N" "$L"
done

echo "==================== GIN BATCH DONE $(date) ===================="
