# Experiment runbook

Commands for every experiment in the paper, including the revision experiments in section 7. Run them from the repository root in the `timp` conda environment (see the README for installation). The backbone settings are fixed in code: `GNN_ARCH` in `scripts/run_timp.py` for GIN and `scripts/config_timp.yaml` for Graphormer-RT. All runs use the Huber loss (δ = 1), deduplication and per-task RT normalization. GPU ids are always passed explicitly.

## 0. Environment
```bash
conda activate timp           # has RDKit and the timp package; run pip install -e . if import timp fails
```

## 1. Data prep (once)
```bash
bash scripts/get_data.sh            # clone RepoRT + download METLIN-SMRT
python scripts/preprocess_graph.py  # -> data/processed_graph/smrt.csv + dataset_graph_report*.npz
```

## 2. Screen: scratch and conventional TL on every dataset
```bash
bash scripts/run_screen.sh "0 1"    # shard across GPUs (single GPU: run_screen.sh 0)
```
Output: `results_screen/{scratch_gin,tl_gin}_report*.csv` and `summary.csv`. A dataset is TL-difficult when `tl_gin` R² is below 0.8.

## 3. A single run with `run_timp.py`
Choose the method with `--strategy scratch|tl|timpani` and the backbone with `--backbone gin|grt`. TIMPANI with GIN:
```bash
python scripts/run_timp.py -t report0264 -s 42 --n_folds 5 --device 0 \
    --backbone gin --strategy timpani --align both --align_meta_batch 4 --meta_steps 4000 \
    --k_support 16 --k_query 16 --finetune_freeze_encoder \
    --pool_exclusion results_screen/pool_exclusion_mode.json --results_dir results_timp_benchmark_gin
```

## 4. Go/no-go check: TIMPANI, TL and scratch
```bash
bash scripts/run_gonogo.sh 0        # GPU id (Graphormer-RT needs a GPU)
```
Output: `results_gonogo/summary.csv`. The check passes if TIMPANI beats TL on GIN and at least ties it on Graphormer-RT.

## 5. Benchmark: 14 targets with a matched per-mode pool
The 14 targets are ten difficult ones (0027 0183 0185 0262 0263 0264 0382 0401 0402 0420) and four easy ones (0327 0390 0391 0397). 0432 and 0435 are dropped: after void removal they have 23 and 52 compounds, below the 100-compound preprocessing floor. 0027 stays with 104 compounds after void removal, 86 of them unique once replicate measurements are deduplicated. Two near-duplicate pairs are merged into one dataset each (0184 into 0183, 0383 into 0382). The pool excludes each target's same-condition replicates (RP 193 / HILIC 28 tasks).
```bash
python scripts/compute_pool_exclusion.py            # -> results_screen/pool_exclusion{,_mode}.json
bash scripts/run_timp_benchmark.sh gin 0 1          # GIN track -> results_timp_benchmark_gin/
bash scripts/run_timp_benchmark.sh grt 0 1          # GRT track -> results_timp_benchmark_grt/ (same pool)
python baselines/stienstra2025/run.py -s 42 --n_folds 5 --device 0   # GRT SC/TL baseline, all 14 (--skip_pretrain to reuse)
```
The GIN scratch and TL baselines come from the screen in `results_screen/`. TIMPANI results are labeled `timp_gin` and `timp_grt`, and the Graphormer-RT baseline is in `baselines/results/summary.csv`.

## 6. External RT baselines
The four published baselines (DNNpwa, MDL-TL, MDC-ANN and Graphormer-RT) each have their own driver:
```bash
bash baselines/run_all_baselines.sh   # all four, 5-fold CV, seed 42 -> baselines/results/summary.csv
```
Each method uses its authors' published training configuration on the same folds. The three non-metadata methods diverge on most low-data folds (catastrophic R²); Graphormer-RT is the only stable external baseline and the primary comparison point.

## 7. Revision experiments: controls and stricter splits
One driver runs every experiment added in revision. Each experiment takes a GPU id and optional targets (default: the ten TL-difficult ones) and writes `results_revision/<experiment>/`. A rerun skips targets whose result CSV is already complete. Logs go to `results_revision/<experiment>/logs/`.
```bash
bash scripts/run_revision.sh pool-files                 # exclusion files (CPU, first)
bash scripts/run_revision.sh all-targets 0              # TIMPANI on the other eligible datasets
SEED=43 bash scripts/run_revision.sh fold-seed 0        # fresh CV partition, TL + TIMPANI
bash scripts/run_revision.sh pool-tl 0                  # TL pre-trained on TIMPANI's pool
bash scripts/run_revision.sh nearest-source 0           # TL from the k = 1, 3, 5 nearest sources
bash scripts/run_revision.sh no-meta 0                  # TIMPANI with --inner_steps 0
bash scripts/run_revision.sh pooled-erm 0               # pool + target training fold, no meta-learning
bash scripts/run_revision.sh compound-disjoint 0        # test-fold molecules removed from the pool
bash scripts/run_revision.sh scaffold 0                 # Bemis-Murcko scaffold split, all arms
bash scripts/run_revision.sh metadata 0                 # Graphormer-RT: permuted metadata, no fine-tuning
python notebook/analyze_overlap.py                      # compound overlap with the pool (CPU)
python notebook/revision_stats.py                       # -> results_revision/analysis.md
```
Split an experiment across GPUs by giving each call a disjoint target list. The fresh partitions use `SEED=43` and `SEED=44`; `compound-disjoint` takes `SEED` the same way.

## Conventions
- Seed 42 (`-s 42`), 5-fold CV, per-task RT normalization, deduplication on.
- Huber loss (δ = 1). Fine-tuning stops early with patience 20.
- TL pre-trains GIN on METLIN-SMRT and Graphormer-RT on the RepoRT pool of the same mode.
- Logs append to `baselines/logs/<...>.log`. If a run fails, check the end of its log.
