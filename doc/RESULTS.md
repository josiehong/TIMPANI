# Results Directory Guide

What each `results_*/` directory holds and which paper artifact it produces. Generated 2026-07-21.

| directory | paper artifact | contents |
|---|---|---|
| `results_gin_batch/` | **Table 4, §6.1** (component ablation) | rungs `tl`/`pool`/`anchor`/`align` × seeds 42–44, 10 TL-difficult targets. (`poolTL_s42` is a mislabeled duplicate of the pool rung — ignore.) |
| `results_repcv/` | **Table 1, App B.1** | repeated-CV benchmark (`timp`, `tl`) for per-dataset significance |
| `results_timp_benchmark_gin/` | Table 1 | GIN+TIMPANI benchmark |
| `results_timp_benchmark_grt/` | **Table 2, App B.2** | Graphormer-RT +TIMPANI / +TL baselines |
| `results_pairwise_diag/` | **Fig 2d–f** | pairwise single-source TL diagnostic (370 source→target pairs) |
| `results_screen/` | target selection + pool exclusions | single-source TL screening; input to `compute_pool_exclusion.py` and most run scripts (16 refs) |
| `results_screen_rerun/` | **Fig 2a–d** | re-run screening read by the motivation plotters |
| `results_dataeff/` | **Fig 3** | data-efficiency subsampling (`sc`/`tl`/`tp`) on 0183, read by `plot_dataeff.py` |
| `results_ablation_0183/` | **App B.4, Table 9** | hyperparameter sensitivity (meta-steps, episode size `k`) on 0183 |
| `results_landscape_ckpt/` | Fig 4 | loss-landscape checkpoints — **CURRENTLY EMPTY**; regenerate via `scripts/run_landscape_ckpt.sh` if Fig 4 needs rebuilding |
| `results_revision/` | revision experiments (§7 of RUNBOOK) | controls, fresh CV partitions, compound-disjoint and scaffold splits, all eligible targets, Graphormer-RT metadata controls; `analysis.md` from `notebook/revision_stats.py` |
