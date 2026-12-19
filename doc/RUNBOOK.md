# Experiment runbook

Commands for every experiment, in the order of the paper. Run them from the repository root in the `timp` conda environment (see the README). Scripts take GPU ids as arguments, skip complete results and log to `baselines/logs/` or the experiment's `logs/` folder. [RESULTS.md](RESULTS.md) lists what each output folder holds.

All runs use 5-fold CV with seed 42 unless stated, the Huber loss (δ = 1), deduplication and per-task RT normalization. Backbone settings are fixed in code: `GNN_ARCH` in `scripts/run_timp.py` for GIN, `scripts/config_timp.yaml` for Graphormer-RT.

## 1. Data
```bash
bash scripts/get_data.sh  # RepoRT + METLIN-SMRT, then preprocess_graph.py
```

## 2. Condition distance vs. molecular overlap (Section 2)
```bash
bash scripts/run_screen.sh "0 1"           # SC and SMRT-pretrained TL on every dataset
bash scripts/run_pairwise_transfer.sh 0    # single-source TL, every source -> ten targets
python notebook/plot_motivation.py         # top row: TL vs. SC, condition distance, overlap
python notebook/plot_pairwise_transfer.py  # bottom row: pairwise diagnostic
python notebook/plot_rt_correlation.py     # RT correlation within the pool
python notebook/plot_dataset_sizes.py      # RepoRT dataset sizes
```
A dataset is TL-difficult when its TL R² is below 0.8.

## 3. TIMPANI vs. TL (Section 5.1)
The benchmark has 14 targets: ten TL-difficult (0027 0180 0183 0185 0262 0263 0264 0382 0401 0420) and four TL-easy (0327 0390 0391 0397). 0432 and 0435 have 23 and 52 compounds after void removal, below the 100-compound floor, and are dropped. 0184 and 0383 are near-duplicates merged into 0183 and 0382. Each target's pool excludes its same-condition replicates (RP 193 / HILIC 28 tasks).
```bash
python scripts/compute_pool_exclusion.py             # matched per-mode pool
bash scripts/run_benchmark.sh gin 0 1                # GIN + TIMPANI; SC and TL come from the screen
bash scripts/run_benchmark.sh grt 0 1                # Graphormer-RT + TIMPANI, same pool
bash scripts/run_experiments.sh pool-files           # exclusion files for the experiments below
SEED=43 bash scripts/run_experiments.sh fold-seed 0  # second CV partition (also SEED=44)
python notebook/analyze_significance.py              # aggregate CI and per-target tests
bash scripts/run_experiments.sh all-targets 0        # TIMPANI on every other eligible dataset
python notebook/plot_all_datasets.py                 # all datasets (run analyze_overlap.py first)
```

## 4. Graphormer-RT and the external baselines (Section 5.2)
```bash
bash baselines/run_baselines.sh              # DNNpwa, MDC-ANN, MDL-TL, Graphormer-RT + TL
for t in report0327 report0390 report0391 report0397; do   # Graphormer-RT + TL, TL-easy targets
  python baselines/stienstra2025/run.py -t $t --skip_pretrain --device 0; done
bash scripts/run_experiments.sh metadata 0   # target metadata removed or permuted
python notebook/analyze_metadata_removal.py  # metadata removal table
python notebook/analyze_missing_metadata.py  # appendix: missing fields across RepoRT (CPU)
```
GPUs per method: `DEVICE_JU`, `DEVICE_WANG`, `DEVICE_LI`, `DEVICE_STIENSTRA`. Each method uses its authors' published training configuration on the same folds.

## 5. Analysis (Section 6)
```bash
bash scripts/run_ablation.sh 0                    # Pool, +Anchor, +Align; seeds 42-44
python notebook/analyze_ablation.py
bash scripts/run_experiments.sh pool-tl 0         # TL pre-trained on TIMPANI's pool
bash scripts/run_experiments.sh pooled-erm 0      # pool + target training fold, no meta-learning
bash scripts/run_experiments.sh nearest-source 0  # TL from the k = 1, 3, 5 nearest sources
bash scripts/run_experiments.sh no-meta 0         # TIMPANI without the inner loop
bash scripts/run_data_efficiency.sh 0 1           # data efficiency on 0183
python notebook/plot_data_efficiency.py
bash scripts/run_loss_landscape.sh 0              # loss landscapes (also the appendix figures)
python notebook/plot_training_landscape.py        # schematic in the introduction
bash scripts/run_hparams.sh 0 1                   # appendix: meta-training hyperparameters
python scripts/run_rf_baseline.py                 # appendix: descriptor random forest on 0183, 0420 (CPU)
```

## 6. Leakage checks
```bash
bash scripts/run_experiments.sh compound-disjoint 0  # test-fold molecules removed from the pool
bash scripts/run_experiments.sh scaffold 0           # Bemis-Murcko scaffold split
python notebook/analyze_overlap.py                   # compound overlap with the pool (CPU)
python notebook/analyze_experiments.py               # -> results_experiments/analysis.md
```
`compound-disjoint` takes `SEED` like `fold-seed`; `scaffold` takes `SEEDS` and `ARMS`. To split an experiment across GPUs, give each call a disjoint target list.
