#!/bin/bash
# Run all baseline methods on all target datasets.
# Must be run from the project root: bash baselines/run_all_baselines.sh
#
# Options:
#   DEVICE_JU=<id>          GPU index for ju2021        (default: 0)
#   DEVICE_WANG=<id>        GPU index for wang2023      (default: 0)
#   DEVICE_LI=<id>          GPU index for li2025        (default: 0)
#   DEVICE_STIENSTRA=<id>   GPU index for stienstra2025 (default: 0)
#   N_FOLDS=<k>             number of folds             (default: 5)
#   SEED=<s>                random seed                 (default: 42)
#   N_WORKERS=<n>           Mordred parallel workers    (default: 8)
#
# Example (4 GPUs):
#   DEVICE_JU=0 DEVICE_WANG=1 DEVICE_LI=2 DEVICE_STIENSTRA=3 \
#     bash baselines/run_all_baselines.sh

set -e

DEVICE_JU=${DEVICE_JU:-0}
DEVICE_WANG=${DEVICE_WANG:-0}
DEVICE_LI=${DEVICE_LI:-0}
DEVICE_STIENSTRA=${DEVICE_STIENSTRA:-0}
N_FOLDS=${N_FOLDS:-5}
SEED=${SEED:-42}

mkdir -p baselines/logs
mkdir -p baselines/results

echo "========================================"
echo " Baseline runner"
echo " N_FOLDS=$N_FOLDS  SEED=$SEED"
echo "========================================"

# -----------------------------------------------------------------------
# Preprocessing (sequential — both steps are idempotent; skip if done).
# Note: wang2023 MG embeddings require the GNN checkpoint produced by
# wang2023/run.py itself, so we only compute MACCS + Mordred here (--no_mg).
# run.py handles MG extraction internally after GNN pretraining.
# -----------------------------------------------------------------------
echo "[pre 1/2] Ju 2021 features (Mordred for SMRT + 11 targets)"
python baselines/ju2021/preprocess.py --all --n_workers ${N_WORKERS:-8} \
    >> baselines/logs/preprocess_ju2021.log 2>&1 \
    || { echo "  FAILED"; tail -20 baselines/logs/preprocess_ju2021.log; exit 1; }
echo "  done"

echo "[pre 2/2] Wang 2023 features (MACCS + Mordred for SMRT + 11 targets)"
# Step 1: preprocess SMRT — establishes MD_kept_cols (reference column selection)
python baselines/wang2023/preprocess.py --datasets SMRT --no_mg --n_workers ${N_WORKERS:-8} \
    >> baselines/logs/preprocess_wang2023.log 2>&1 \
    || { echo "  SMRT FAILED"; tail -20 baselines/logs/preprocess_wang2023.log; exit 1; }
# Step 2: preprocess targets aligned to SMRT columns (avoids MD shape mismatch at fine-tune)
python baselines/wang2023/preprocess.py \
    --datasets report0027 report0183 report0184 \
               report0263 report0264 report0382 report0383 \
               report0401 report0420 report0432 report0435 \
    --align_to baselines/wang2023/data/SMRT_wang2023.npz \
    --no_mg --n_workers ${N_WORKERS:-8} \
    >> baselines/logs/preprocess_wang2023.log 2>&1 \
    || { echo "  TARGETS FAILED"; tail -20 baselines/logs/preprocess_wang2023.log; exit 1; }
echo "  done"

echo "Preprocessing complete. Starting methods..."
echo "========================================"

# -----------------------------------------------------------------------
# Ju 2021 — all 11 datasets
# Pretrain weighted AE + DNN on SMRT, fine-tune on each target.
# -----------------------------------------------------------------------
echo "[1/4] Ju 2021 (all 11 datasets)"
python baselines/ju2021/run.py \
    --n_folds $N_FOLDS \
    -s $SEED \
    --device $DEVICE_JU \
    > baselines/logs/ju2021.log 2>&1 &
JU_PID=$!

# -----------------------------------------------------------------------
# Wang 2023 — all 11 datasets
# Uses self-contained GNN encoder (wang2023/gnn_encoder.py).
# Pretrain GNN on D1 in-silico HILIC, then pretrain 7 adaptive MLPs on
# SMRT, combination-select per target, 5-fold CV.
# -----------------------------------------------------------------------
echo "[2/4] Wang 2023 (all 11 datasets)"
python baselines/wang2023/run.py \
    --n_folds $N_FOLDS \
    -s $SEED \
    --device $DEVICE_WANG \
    > baselines/logs/wang2023.log 2>&1 &
WANG_PID=$!

# -----------------------------------------------------------------------
# Li 2025 — all 11 datasets
# Pretrain two mode-specific DNNs (RP + HILIC), fine-tune on each target.
# -----------------------------------------------------------------------
echo "[3/4] Li 2025 (all 11 datasets)"
python baselines/li2025/run.py \
    --n_folds $N_FOLDS \
    -s $SEED \
    --device $DEVICE_LI \
    > baselines/logs/li2025.log 2>&1 &
LI_PID=$!

# -----------------------------------------------------------------------
# Stienstra 2025 — all 11 datasets
# Pretrain two mode-specific Graphormer-RT models (RP + HILIC),
# fine-tune on each target.
# -----------------------------------------------------------------------
echo "[4/4] Stienstra 2025 (all 11 datasets)"
python baselines/stienstra2025/run.py \
    --n_folds $N_FOLDS \
    -s $SEED \
    --device $DEVICE_STIENSTRA \
    > baselines/logs/stienstra2025.log 2>&1 &
STIENSTRA_PID=$!

# -----------------------------------------------------------------------
# Wait for all jobs
# -----------------------------------------------------------------------
echo "Waiting for all methods to complete..."
wait $JU_PID        && echo "  Ju 2021 done"        || echo "  Ju 2021 FAILED (exit $?)"
wait $WANG_PID      && echo "  Wang 2023 done"      || echo "  Wang 2023 FAILED (exit $?)"
wait $LI_PID        && echo "  Li 2025 done"        || echo "  Li 2025 FAILED (exit $?)"
wait $STIENSTRA_PID && echo "  Stienstra 2025 done" || echo "  Stienstra 2025 FAILED (exit $?)"

echo ""
echo "========================================"
echo " All baselines complete."
echo " Results: baselines/results/summary.csv"
echo "========================================"
cat baselines/results/summary.csv 2>/dev/null || echo "(summary.csv not yet written)"
