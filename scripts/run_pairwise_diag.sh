#!/usr/bin/env bash
# =============================================================================
# PAIRWISE TRANSFER DIAGNOSTIC  (strengthens the paper's headline: fig:motivation)
# -----------------------------------------------------------------------------
# The current diagnostic correlates single-source TL R^2 with condition-distance
# to ONE fixed source (METLIN-SMRT), across ~36 targets. This experiment makes it
# far stronger: for MANY (source, target) pairs it runs single-source TL from an
# ARBITRARY RepoRT source dataset (new --upstream single path in run_timp.py) and
# fine-tunes on the target. Regressing the resulting transfer R^2 on the
# source->target condition-distance vs. molecular-overlap (analyze_pairwise_diag.py)
# then shows WITHIN each target that closer-condition sources transfer better --
# controlling for target difficulty and removing the "it's just SMRT" objection.
#
# Sharding: this script pre-trains ONE init per SOURCE and reuses it across all
# targets, so shard by SOURCE across GPUs (disjoint source lists -> no checkpoint
# races). Each GPU gets its own meta_dir as a second safety net.
#
#   bash scripts/run_pairwise_diag.sh <GPU> [source_id ...]      # default: all sources
# Example on 4 GPUs (split the 38 sources 4 ways -- see the plan doc):
#   bash scripts/run_pairwise_diag.sh 0 report0027 report0179 ... &
#   bash scripts/run_pairwise_diag.sh 1 report0189 report0190 ... &   # etc.
#
# Idempotent: skips any (source,target) whose 5-fold CSV already exists.
# Results -> results_pairwise_diag/  (one CSV per pair: diag_<source>_<target>.csv)
# =============================================================================
set -uo pipefail
REPO="${TIMPANI_ROOT:-/data/yuhhong/TIMPANI}"
export PATH="${GNN_BIN:-/home/yuhhong/miniconda3/envs/gnn/bin}:$PATH"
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
echo "Analyze with:  python notebook/analyze_pairwise_diag.py"
