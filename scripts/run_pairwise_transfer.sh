#!/usr/bin/env bash
# Pairwise transfer diagnostic (motivation figure, bottom row): single-source TL from each RepoRT
# source dataset to each of the ten TL-difficult targets. One pre-trained init per source is reused
# across targets, so shard by source across GPUs.
#   bash scripts/run_pairwise_transfer.sh <gpu> [source ...]      # default: every dataset as a source
# Results: results_pairwise_diag/diag_<source>_<target>.csv; analyze with
# notebook/plot_pairwise_transfer.py. Complete pairs are skipped.
set -uo pipefail
REPO="${TIMPANI_ROOT:-$(cd "$(dirname "$0")/.." && pwd)}"
cd "$REPO"

GPU="${1:-0}"; shift || true
OUT=results_pairwise_diag
CK="$OUT/ckpt_gpu$GPU"                 # per-GPU meta_dir: source inits never collide across shards
LOG=baselines/logs
mkdir -p "$OUT" "$CK" "$LOG"

# All 38 screened RepoRT datasets are candidate sources; the 10 TL-difficult are targets.
ALL_SOURCES=$(ls data/processed_graph/dataset_graph_report*.npz \
              | sed -E 's#.*_(report[0-9]+)\.npz#\1#' | sort -u)
TARGETS="report0027 report0183 report0185 report0180 report0262 report0263 report0264 report0382 report0401 report0420"
SOURCES="${*:-$ALL_SOURCES}"          # optional CLI source subset for GPU sharding

# single-source pre-train from a small dataset: 2000 steps is plenty (one task); fine-tune as screen.
PRE="--meta_steps 2000 --k_support 16 --k_query 16 --finetune_epochs 500"
have(){ local f="$OUT/diag_$1_$2.csv"; [ -f "$f" ] && [ "$(wc -l < "$f")" -ge 6 ]; }

echo "==================== PAIRWISE DIAGNOSTIC (gpu $GPU) $(date) ===================="
echo "sources: $(echo $SOURCES | wc -w) | targets: $(echo $TARGETS | wc -w)"
for src in $SOURCES; do
  for tgt in $TARGETS; do
    [ "$src" = "$tgt" ] && continue                       # no self-transfer
    if have "$src" "$tgt"; then echo "[skip] $src -> $tgt"; continue; fi
    echo "[run ] $src -> $tgt  $(date +%T)"
    python scripts/run_timp.py -t "$tgt" -s 42 --n_folds 5 --device "$GPU" \
      --backbone gin --strategy tl --upstream single --source_ds "$src" $PRE \
      --meta_dir "$CK" --method_label "diag_$src" --results_dir "$OUT" \
      >> "$LOG/diag_${src}_${tgt}.log" 2>&1 \
      && echo "   OK $src -> $tgt $(date +%T)" \
      || echo "   FAIL $src -> $tgt (see $LOG/diag_${src}_${tgt}.log)"
  done
done
echo "==================== PAIRWISE DIAGNOSTIC DONE (gpu $GPU) $(date) ===================="
