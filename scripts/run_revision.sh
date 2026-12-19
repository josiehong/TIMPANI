#!/usr/bin/env bash
# Revision experiments: controls and stricter splits requested in review.
# Run from the repository root:
#   bash scripts/run_revision.sh <experiment> [gpu] [target ...]
#   bash scripts/run_revision.sh                 # = camera-ready on GPU 0
#
# Targets default to the ten TL-difficult ones (all-targets: every eligible target
# outside the paper's benchmark). Results go to results_revision/<experiment>/, and
# a target whose result CSV is complete is skipped, and a partial one is deleted and rerun.
#
#   pool-files         exclusion files for new targets and nearest sources (CPU, run first)
#   all-targets        TIMPANI on the remaining eligible RepoRT datasets
#   fold-seed          TL and TIMPANI on a fresh CV partition (SEED, default 43)
#   pool-tl            TL pre-trained on TIMPANI's pool, without the target
#   nearest-source     TL pre-trained on the k condition-nearest sources, k = 1, 3, 5
#   no-meta            TIMPANI without the meta-learning inner loop
#   pooled-erm         pre-training on the pool plus the target's training fold
#   compound-disjoint  TIMPANI with test-fold molecules removed from the pool (SEED, default 42)
#   scaffold           Bemis-Murcko scaffold split for each seed in SEEDS (default "43 44")
#                      and each arm in ARMS (default "tl timp"; also: scratch pooltl).
#                      Seed 42 keeps the original labels, other seeds get a _fs<seed> suffix.
#   metadata           Graphormer-RT with permuted metadata, and without fine-tuning
#   metadata-noft-permuted
#                      only the permuted-metadata run without fine-tuning
#   camera-ready       (default) the runs still missing for the camera-ready version:
#                      scaffold seeds 43 and 44 (TL, TIMPANI) and metadata-noft-permuted
set -uo pipefail
EXP="${1:-camera-ready}"
GPU="${2:-0}"
shift $(($# < 2 ? $# : 2))

T10="report0027 report0183 report0185 report0180 report0262 report0263 report0264
     report0382 report0401 report0420"
T4="report0327 report0390 report0391 report0397"
# Screened RepoRT datasets with a TL baseline; 0184 and 0383 are merged into 0183 and 0382.
ELIGIBLE="$T10 $T4 report0179 report0182 report0188 report0189 report0190 report0191
          report0193 report0196 report0197 report0198 report0199 report0200 report0202
          report0203 report0204 report0329 report0392 report0400 report0402 report0403
          report0428 report0438"

OUT="results_revision/${EXP//-/_}"
CKPT="$OUT/ckpt"
BASE_EXCL=results_screen/pool_exclusion_mode.json
POOL_FILES=results_revision/pool_files
SMRT_TL="--upstream smrt --finetune_epochs 500"
POOL_TL="--strategy tl --upstream pool --pool_min_mols 32 --meta_steps 4000 --finetune_epochs 500"
TIMP="--strategy timpani --align both --align_meta_batch 4 --meta_steps 4000
      --k_support 16 --k_query 16 --max_per_ds 100 --finetune_freeze_encoder"

complete() { [ -f "$1" ] && [ "$(wc -l < "$1")" -ge 6 ]; }   # header + 5 folds
# done_or_reset <csv>: true if complete; otherwise delete a partial file from a crashed
# run, because results are appended and its folds would otherwise be counted twice
done_or_reset() {
  if complete "$1"; then return 0; fi
  if [ -f "$1" ]; then echo "removing incomplete $1"; rm -f "$1"; fi
  return 1
}
excl() {                                                       # pool exclusion for a target
  local f="$POOL_FILES/per_target/$1.json"
  if [ -f "$f" ]; then echo "$f"; else echo "$BASE_EXCL"; fi
}
use_smrt_ckpt() {                     # the SMRT checkpoint is target- and fold-independent
  mkdir -p "$CKPT"
  [ -f "$CKPT/tl_init_smrt.pt" ] || cp checkpoints_timp/tl_init_smrt.pt "$CKPT/"
}

# run <label> <target> <seed> [run_timp.py args ...]
run() {
  local label=$1 t=$2 seed=$3 log="$OUT/logs/$1_$2.log"
  shift 3
  if done_or_reset "$OUT/${label}_$t.csv"; then echo "skip $label $t"; return; fi
  mkdir -p "$OUT/logs" "$CKPT"
  echo "[$EXP] $label $t $(date +%T)"
  python scripts/run_timp.py -t "$t" -s "$seed" --n_folds 5 --device "$GPU" --backbone gin \
    --meta_dir "$CKPT" --method_label "$label" --results_dir "$OUT" "$@" > "$log" 2>&1 \
    || echo "[$EXP] $label $t FAILED, see $log"
}

# grt <out dir> <label> <target> [run.py args ...]
grt() {
  local dir=$1 label=$2 t=$3 log="$OUT/logs/$(basename "$1")_$2_$3.log"
  shift 3
  if done_or_reset "$dir/${label}_$t.csv"; then echo "skip $label $t"; return; fi
  mkdir -p "$OUT/logs"
  echo "[$EXP] $label $t $(date +%T)"
  python baselines/stienstra2025/run.py -t "$t" --device "$GPU" --skip_pretrain \
    --results_dir "$dir" "$@" > "$log" 2>&1 \
    || echo "[$EXP] $label $t FAILED, see $log"
}

# scaffold_seed <seed> <arm ...>: scaffold-split runs for one fold seed
scaffold_seed() {
  local seed=$1 sfx="" base="$OUT/ckpt" arm t
  shift
  if [ "$seed" != 42 ]; then sfx="_fs$seed"; base="$OUT/ckpt_s$seed"; fi
  for arm in "$@"; do
    case "$arm" in
      scratch)
        CKPT="$base"; use_smrt_ckpt
        for t in $TARGETS; do
          run "scratch_scaf$sfx" "$t" "$seed" --split scaffold --strategy scratch $SMRT_TL
        done ;;
      tl)
        CKPT="$base"; use_smrt_ckpt
        for t in $TARGETS; do
          run "tl_scaf$sfx" "$t" "$seed" --split scaffold --strategy tl $SMRT_TL
        done ;;
      timp)
        CKPT="$base"
        for t in $TARGETS; do
          run "timp_scaf$sfx" "$t" "$seed" --split scaffold $TIMP --pool_exclusion "$(excl "$t")"
        done ;;
      pooltl)
        CKPT="${base}_pooltl"
        for t in $TARGETS; do
          run "pooltl_scaf$sfx" "$t" "$seed" --split scaffold $POOL_TL --max_per_ds 100 \
            --pool_exclusion "$(excl "$t")"
        done ;;
      *) echo "unknown scaffold arm: $arm" >&2 ;;
    esac
  done
}

# metadata_noft_permuted: Graphormer-RT, target metadata permuted, no target fine-tuning
metadata_noft_permuted() {
  local t
  for t in $TARGETS; do
    grt "$OUT/noft" stienstra2025_shuffle100 "$t" --finetune_epochs 0 \
      --degrade_meta_mode shuffle --degrade_meta_rate 1
  done
}

TARGETS="${*:-$T10}"
case "$EXP" in
  pool-files)
    python scripts/make_pool_files.py per-target $ELIGIBLE
    python scripts/make_pool_files.py nearest $T10
    ;;
  all-targets)
    [ $# -gt 0 ] || TARGETS=$(for t in $ELIGIBLE; do
      [[ " $T10 $T4 " == *" $t "* ]] || echo "$t"; done)
    for t in $TARGETS; do run timp_gin "$t" 42 $TIMP --pool_exclusion "$(excl "$t")"; done
    ;;
  fold-seed)
    SEED="${SEED:-43}"
    CKPT="$OUT/ckpt_s$SEED"
    use_smrt_ckpt
    for t in $TARGETS; do
      run "tl_fs$SEED" "$t" "$SEED" --strategy tl $SMRT_TL
      run "timp_fs$SEED" "$t" "$SEED" $TIMP --pool_exclusion "$(excl "$t")"
    done
    ;;
  pool-tl)
    for t in $TARGETS; do
      run pooltl "$t" 42 $POOL_TL --max_per_ds 100 --pool_exclusion "$(excl "$t")"
    done
    ;;
  nearest-source)
    for k in 1 3 5; do
      CKPT="$OUT/ckpt/top$k"
      for t in $TARGETS; do
        run "pooltl_top$k" "$t" 42 $POOL_TL --max_per_ds 0 \
          --pool_exclusion "$POOL_FILES/nearest/${t}_top$k.json"
      done
    done
    ;;
  no-meta)
    for t in $TARGETS; do
      run timp_noinner "$t" 42 $TIMP --inner_steps 0 --pool_exclusion "$(excl "$t")"
    done
    ;;
  pooled-erm)
    for t in $TARGETS; do
      run pooled_erm "$t" 42 $POOL_TL --max_per_ds 100 --pool_add_target_train \
        --pool_target_prob 0.2 --pool_exclusion "$(excl "$t")"
    done
    ;;
  compound-disjoint)
    SEED="${SEED:-42}"
    label=timp_disjoint
    if [ "$SEED" != 42 ]; then label="timp_disjoint_fs$SEED"; CKPT="$OUT/ckpt_s$SEED"; fi
    for t in $TARGETS; do
      run "$label" "$t" "$SEED" $TIMP --pool_exclude_test_mols --pool_exclusion "$(excl "$t")"
    done
    ;;
  scaffold)
    for s in ${SEEDS:-43 44}; do scaffold_seed "$s" ${ARMS:-tl timp}; done
    ;;
  metadata)
    for t in $TARGETS; do
      grt "$OUT" stienstra2025_shuffle100 "$t" --degrade_meta_mode shuffle --degrade_meta_rate 1
      grt "$OUT/noft" stienstra2025 "$t" --finetune_epochs 0
      grt "$OUT/noft" stienstra2025_field100 "$t" --finetune_epochs 0 --degrade_meta_rate 1
    done
    metadata_noft_permuted
    ;;
  metadata-noft-permuted)
    OUT="results_revision/metadata"
    metadata_noft_permuted
    ;;
  camera-ready)
    OUT="results_revision/scaffold"
    for s in 43 44; do scaffold_seed "$s" tl timp; done
    OUT="results_revision/metadata"
    metadata_noft_permuted
    ;;
  *)
    echo "unknown experiment: $EXP (see the header of $0)" >&2
    exit 1
    ;;
esac
echo "[$EXP] done $(date)"
