# Output folders

What each output folder holds and the script that writes it, in the order of the paper. The commands are in [RUNBOOK.md](RUNBOOK.md).

| Folder | Written by | Used for |
|---|---|---|
| `results_screen_rerun/` | `run_screen.sh` | SC and TL on every dataset: TL-difficult selection, Section 2, GIN baselines |
| `results_pairwise_diag/` | `run_pairwise_diag.sh` | pairwise single-source TL (Section 2, bottom row) |
| `results_screen/` | `compute_pool_exclusion.py` | pool-exclusion files shared by all TIMPANI runs |
| `results_timp_benchmark_gin/`, `_grt/` | `run_timp_benchmark.sh` | TIMPANI on the 14 benchmark targets |
| `baselines/results/` | `run_all_baselines.sh`, `run_experiments.sh metadata` | external baselines, Graphormer-RT + TL, metadata removal (`stienstra2025_field100`) |
| `results_gin_batch/` | `run_ablation.sh` | component ablation, seeds 42-44 |
| `results_dataeff/` | `run_dataeff.sh` | data efficiency on 0183 |
| `results_landscape_ckpt/` | `run_landscape_ckpt.sh` | metrics of the loss-landscape runs; checkpoints go to `checkpoints_timp/` |
| `results_ablation_0183/` | `ablation_0183.sh` | meta-training hyperparameter sensitivity |
| `results_experiments/<experiment>/` | `run_experiments.sh` | fresh CV partitions, all datasets, metadata controls, pool controls, compound-disjoint and scaffold splits; `analysis.md` from `experiment_stats.py` |
