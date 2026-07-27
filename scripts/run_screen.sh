#!/usr/bin/env bash
# Re-screen all preprocessed RepoRT datasets (>100 compounds) with SC + conventional TL(SMRT)
# on the pure-torch GIN, to re-identify the TL-difficult set (TL R^2 < 0.8) for the Limitations
# section under the new backbone. TL pre-trains once on METLIN-SMRT and reuses the checkpoint.
# Results for EVERY screened dataset (difficult and easy) are saved to results_screen/.
#   bash scripts/run_screen.sh                 # default: GPUs 0 1 2 (sharded)
#   bash scripts/run_screen.sh "0 1 2"         # shard across the listed GPUs
#   bash scripts/run_screen.sh 0               # single GPU
#   bash scripts/run_screen.sh -1              # CPU
# Prereq: bash scripts/get_data.sh (SMRT enabled) + python scripts/preprocess_graph.py  -> smrt.csv + NPZs
set -uo pipefail
read -r -a GPUS <<< "${1:-0 1 2}"    # space-separated GPU ids -> array
OUT=results_screen
LOGDIR=baselines/logs
CKPT=checkpoints_timp/tl_init_smrt.pt
mkdir -p "$LOGDIR" "$OUT"

if [ ! -f data/processed_graph/smrt.csv ]; then
  echo "ERROR: data/processed_graph/smrt.csv missing — run get_data.sh + preprocess_graph.py first." >&2
  exit 1
fi

mapfile -t TARGETS < <(ls data/processed_graph/dataset_graph_report*.npz 2>/dev/null \
                       | sed -E 's#.*dataset_graph_(report[0-9]+)\.npz#\1#' | sort -u)
if [ ${#TARGETS[@]} -eq 0 ]; then echo "ERROR: no dataset_graph_report*.npz found." >&2; exit 1; fi
echo "=== screening ${#TARGETS[@]} datasets on GPUs: ${GPUS[*]} (SC + TL-SMRT, GIN) ==="

run() {  # <strategy> <target> <device>
  python scripts/run_timp.py -t "$2" -s 42 --n_folds 5 --device "$3" \
    --backbone gin --strategy "$1" --upstream smrt \
    --meta_steps 4000 --finetune_epochs 500 --results_dir "$OUT" \
    >> "$LOGDIR/screen_${1}_${2}.log" 2>&1 \
    && echo "  OK $1 $2 (gpu $3)" || { echo "  FAIL $1 $2 (gpu $3) — see $LOGDIR/screen_${1}_${2}.log"; tail -12 "$LOGDIR/screen_${1}_${2}.log"; }
}

# Prime the shared SMRT pre-train checkpoint ONCE (first target, first GPU) so the parallel
# queues below don't race to create it. The first target is fully screened here.
FIRST="${TARGETS[0]}"
echo "[$(date +%T)] priming SMRT checkpoint via $FIRST on gpu ${GPUS[0]}"
run scratch "$FIRST" "${GPUS[0]}"
run tl      "$FIRST" "${GPUS[0]}"          # creates $CKPT (reused by every tl below)
[ -f "$CKPT" ] || { echo "ERROR: SMRT pre-train did not produce $CKPT — see $LOGDIR/screen_tl_${FIRST}.log" >&2; exit 1; }

# Shard the remaining targets across GPUs: one sequential queue per GPU, queues run in parallel.
REST=("${TARGETS[@]:1}")
NG=${#GPUS[@]}
queue() {  # <device> <target...>
  local D="$1"; shift
  for T in "$@"; do
    echo "[$(date +%T)] [gpu $D] $T"
    run scratch "$T" "$D"
    run tl      "$T" "$D"
  done
}
declare -a Q
for i in "${!REST[@]}"; do
  gi=$(( i % NG ))
  Q[$gi]="${Q[$gi]:-} ${REST[$i]}"
done
for gi in "${!GPUS[@]}"; do
  queue "${GPUS[$gi]}" ${Q[$gi]:-} &        # unquoted: word-split the queue's targets
done
wait

# Rebuild summary.csv single-threaded from the safely-written per-target CSVs (parallel
# save_summary appends could otherwise interleave). Per-target files are the source of truth.
python - "$OUT" <<'PY'
import glob, os, re, sys
sys.path.insert(0, ".")
from timp.data.evaluate import save_summary
out = sys.argv[1]
sp = os.path.join(out, "summary.csv")
if os.path.exists(sp): os.remove(sp)
seen = set()
for f in sorted(glob.glob(os.path.join(out, "*_report*.csv"))):
    m = re.match(r"(.+)_(report\d+)$", os.path.basename(f)[:-4])
    if not m: continue
    key = (m.group(1), m.group(2))
    if key in seen: continue
    seen.add(key)
    save_summary(out, m.group(1), m.group(2))
print(f"rebuilt {sp} from {len(seen)} (method,target) results")
PY
echo "=== DONE. TL-difficult = datasets with tl_gin R2 < 0.8 in $OUT/summary.csv ==="
