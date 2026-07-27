#!/usr/bin/env bash
# Data-efficiency on report0183 (GIN): SC / TL(SMRT) / TIMPANI(mode-pool) vs. target train size.
# --subsample_n caps the target TRAIN fold (test untouched); it limits BOTH the Stage-1 anchor and
# Stage-2 fine-tune (run_timp.py:498). TIMPANI uses the mode-matched pool (deployment-realistic,
# matching the main benchmark), NOT SMRT-only. Sizes fit 0183's ~92-compound 5-fold train fold;
# the top point (label 92) is the FULL train fold (subsample_n=0). Results -> results_dataeff/.
set -uo pipefail
cd /data/yuhhong/TIMPANI
export PATH=/home/yuhhong/miniconda3/envs/gnn/bin:$PATH
OUT=results_dataeff; LOG=baselines/logs; mkdir -p "$OUT" "$LOG"
EXCL=results_screen/pool_exclusion_mode.json
DLOG="$LOG/dataeff.log"

sc(){ python scripts/run_timp.py -t report0183 -s 42 --n_folds 5 --device "$2" --backbone gin \
      --strategy scratch --finetune_epochs 500 --subsample_n "$1" --method_label "sc_n$3" \
      --results_dir "$OUT" >> "$LOG/de_sc_$3.log" 2>&1; }
tl(){ python scripts/run_timp.py -t report0183 -s 42 --n_folds 5 --device "$2" --backbone gin \
      --strategy tl --upstream smrt --finetune_epochs 500 --subsample_n "$1" --method_label "tl_n$3" \
      --results_dir "$OUT" >> "$LOG/de_tl_$3.log" 2>&1; }
tp(){ python scripts/run_timp.py -t report0183 -s 42 --n_folds 5 --device "$2" --backbone gin \
      --strategy timpani --align both --align_meta_batch 4 --meta_steps 4000 --k_support 16 --k_query 16 \
      --max_per_ds 100 --finetune_freeze_encoder --pool_exclusion "$EXCL" --subsample_n "$1" \
      --method_label "tp_n$3" --results_dir "$OUT" >> "$LOG/de_tp_$3.log" 2>&1; }

run_size(){ local N="$1" D="$2" L="$3"
  echo "[$(date +%T)] size $L (subsample_n=$N) gpu$D" >>"$DLOG"
  sc "$N" "$D" "$L"; tl "$N" "$D" "$L"; tp "$N" "$D" "$L"
  echo "  OK size $L" >>"$DLOG"; }

echo "[$(date +%F_%T)] dataeff start (0183 GIN; sizes 40 60 80 92-full)" >>"$DLOG"
{ run_size 40 0 40; run_size 80 0 80; } &     # GPU 0 queue
{ run_size 60 1 60; run_size  0 1 92; } &     # GPU 1 queue (N=0 -> full train fold, labeled 92)
wait

python - "$OUT" <<'PY'
import glob, os, re, sys; sys.path.insert(0, ".")
from timp.data.evaluate import save_summary
out = sys.argv[1]; sp = os.path.join(out, "summary.csv")
if os.path.exists(sp): os.remove(sp)
seen = set()
for f in sorted(glob.glob(os.path.join(out, "*_report*.csv"))):
    m = re.match(r"(.+)_(report\d+)$", os.path.basename(f)[:-4])
    if not m: continue
    k = (m.group(1), m.group(2))
    if k in seen: continue
    seen.add(k); save_summary(out, m.group(1), m.group(2))
print("rebuilt", sp, "from", len(seen))
PY
echo "[$(date +%F_%T)] dataeff DONE -> $OUT/summary.csv" >>"$DLOG"
