#!/usr/bin/env bash
# Data efficiency (figure "The Advantage Emerges as Target Data Grow"): SC, TL (SMRT) and TIMPANI
# on report0183 with the training fold capped at 40, 60, 80 and all 92 compounds (--subsample_n;
# the test fold is untouched).
#   bash scripts/run_data_efficiency.sh [gpu0] [gpu1]
# Results: results_dataeff/summary.csv; plot with notebook/plot_data_efficiency.py.
set -uo pipefail
cd "$(dirname "$0")/.."
G0="${1:-0}"; G1="${2:-$G0}"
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
{ run_size 40 "$G0" 40; run_size 80 "$G0" 80; } &
{ run_size 60 "$G1" 60; run_size 0 "$G1" 92; } &     # N=0: the full training fold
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
