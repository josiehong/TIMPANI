#!/usr/bin/env bash
# Re-run of the SC + conventional-TL(SMRT) screen on GIN under the CURRENT void-filtered pipeline
# (_load_target applies determine_thr). Writes to results_screen_rerun/ (NON-destructive; the live
# results_screen/ is left untouched for comparison). TL reuses the existing SMRT checkpoint.
#   bash scripts/run_screen_rerun.sh "0 1"
set -uo pipefail
read -r -a GPUS <<< "${1:-0 1}"
OUT=results_screen_rerun
LOGDIR=baselines/logs
CKPT=checkpoints_timp/tl_init_smrt.pt
mkdir -p "$LOGDIR" "$OUT"

if [ ! -f data/processed_graph/smrt.csv ]; then
  echo "ERROR: data/processed_graph/smrt.csv missing." >&2; exit 1
fi
if [ ! -f "$CKPT" ]; then
  echo "ERROR: $CKPT missing — TL would re-pretrain; aborting." >&2; exit 1
fi

mapfile -t TARGETS < <(ls data/processed_graph/dataset_graph_report*.npz 2>/dev/null \
                       | sed -E 's#.*dataset_graph_(report[0-9]+)\.npz#\1#' | sort -u)
[ ${#TARGETS[@]} -gt 0 ] || { echo "ERROR: no NPZs found." >&2; exit 1; }
echo "[$(date +%F_%T)] screen rerun: ${#TARGETS[@]} datasets on GPUs ${GPUS[*]} -> $OUT" | tee -a "$LOGDIR/screen_rerun.log"

run() {  # <strategy> <target> <device>
  python scripts/run_timp.py -t "$2" -s 42 --n_folds 5 --device "$3" \
    --backbone gin --strategy "$1" --upstream smrt \
    --meta_steps 4000 --finetune_epochs 500 --results_dir "$OUT" \
    >> "$LOGDIR/screenrr_${1}_${2}.log" 2>&1 \
    && echo "  OK $1 $2 (gpu $3)" >>"$LOGDIR/screen_rerun.log" \
    || echo "  FAIL $1 $2 (gpu $3) — see $LOGDIR/screenrr_${1}_${2}.log" >>"$LOGDIR/screen_rerun.log"
}

NG=${#GPUS[@]}
queue() {  # <device> <target...>
  local D="$1"; shift
  for T in "$@"; do
    echo "[$(date +%T)] [gpu $D] $T" >>"$LOGDIR/screen_rerun.log"
    run scratch "$T" "$D"
    run tl      "$T" "$D"
  done
}
declare -a Q
for i in "${!TARGETS[@]}"; do Q[$(( i % NG ))]="${Q[$(( i % NG ))]:-} ${TARGETS[$i]}"; done
for gi in "${!GPUS[@]}"; do queue "${GPUS[$gi]}" ${Q[$gi]:-} & done
wait

python - "$OUT" <<'PY'
import glob, os, re, sys
sys.path.insert(0, ".")
from timp.data.evaluate import save_summary
out = sys.argv[1]; sp = os.path.join(out, "summary.csv")
if os.path.exists(sp): os.remove(sp)
seen = set()
for f in sorted(glob.glob(os.path.join(out, "*_report*.csv"))):
    m = re.match(r"(.+)_(report\d+)$", os.path.basename(f)[:-4])
    if not m: continue
    key = (m.group(1), m.group(2))
    if key in seen: continue
    seen.add(key); save_summary(out, m.group(1), m.group(2))
print(f"rebuilt {sp} from {len(seen)} results")
PY
echo "[$(date +%F_%T)] screen rerun DONE -> $OUT/summary.csv" | tee -a "$LOGDIR/screen_rerun.log"
