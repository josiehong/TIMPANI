# Experiment runbook

Reproducible commands for the TIMPANI / GIN experiments. Run from the repo root in the `gnn` conda
env. Backbone is fixed (`GNN_ARCH` in `scripts/run_timp.py` for GIN, `scripts/config_timp.yaml` for
Graphormer-RT); loss is Huber(δ=1); dedup and per-task RT normalization are always on. This machine
has 2 GPUs (0, 1) — pass ids explicitly.

## 0. Environment
```bash
conda activate gnn            # RDKit + installed `timp` package (pip install -e . if `import timp` fails)
```

## 1. Data prep (once)
```bash
bash scripts/get_data.sh            # clone RepoRT + download METLIN-SMRT
python scripts/preprocess_graph.py  # -> data/processed_graph/smrt.csv + dataset_graph_report*.npz
```

## 2. Screen — SC + conventional TL over all datasets
```bash
bash scripts/run_screen.sh "0 1"    # shard across GPUs (single GPU: run_screen.sh 0)
```
Output: `results_screen/{scratch_gin,tl_gin}_report*.csv` + `summary.csv`. TL-difficult = `tl_gin` R² < 0.8.

## 3. Single run — the `run_timp.py` driver
`--strategy scratch|tl|timpani`, `--backbone gin|grt`. Example (TIMPANI, GIN):
```bash
python scripts/run_timp.py -t report0264 -s 42 --n_folds 5 --device 0 \
    --backbone gin --strategy timpani --align both --align_meta_batch 4 --meta_steps 4000 \
    --k_support 16 --k_query 16 --finetune_freeze_encoder \
    --pool_exclusion results_screen/pool_exclusion_mode.json --results_dir results_timp_benchmark_gin
```

## 4. Go/no-go — TIMPANI vs TL vs scratch
```bash
bash scripts/run_gonogo.sh 0        # GPU id; GRT needs a GPU
```
Output: `results_gonogo/summary.csv`. GO if TIMPANI > TL on GIN and ≥ TL on GRT.

## 5. Benchmark — 14 targets at a matched per-mode pool
Targets (14): difficult 0027 0183 0185 0262 0263 0264 0382 0401 0402 0420 + easy 0327 0390 0391 0397.
(0432/0435 dropped: 23/52 compounds after void removal, below the 100-compound preprocessing floor.
0027 kept: 104 compounds after void removal — deduplicating replicate measurements leaves 86 unique.)
Two near-duplicate pairs are merged into their representatives (report 0184→0183, 0383→0382).
The pool excludes each target's same-condition replicates (RP 193 / HILIC 28 tasks).
```bash
python scripts/compute_pool_exclusion.py            # -> results_screen/pool_exclusion{,_mode}.json
bash scripts/run_timp_benchmark.sh gin 0 1          # GIN track -> results_timp_benchmark_gin/
bash scripts/run_timp_benchmark.sh grt 0 1          # GRT track -> results_timp_benchmark_grt/ (same pool)
python baselines/stienstra2025/run.py -s 42 --n_folds 5 --device 0   # GRT SC/TL baseline, all 14 (--skip_pretrain to reuse)
```
GIN SC/TL baselines are already in `results_screen/`. Output labels: `timp_gin` / `timp_grt`;
Stienstra GRT baseline in `baselines/results/summary.csv`.

## 6. External RT baselines — the four-method comparison
The four comparison baselines (DNNpwa, MDL-TL, MDC-ANN, Graphormer-RT) run from their own drivers:
```bash
bash baselines/run_all_baselines.sh   # all four, 5-fold CV, seed 42 -> baselines/results/summary.csv
```
Each method uses its authors' published training configuration on the same folds. The three
non-metadata methods diverge on most low-data folds (catastrophic R²); Graphormer-RT is the only
stable external baseline and the primary comparison point.

## Conventions
- Seed 42 (`-s 42`), 5-fold CV, per-task RT normalization, dedup on.
- Loss Huber(δ=1); fine-tune early-stops (patience 20). GIN TL upstream = METLIN-SMRT; GRT = RepoRT mode-pool.
- Logs append to `baselines/logs/<...>.log` — read the tail on failure.
