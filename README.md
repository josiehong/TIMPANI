<p align="center">
  <a href="https://github.com/josiehong/TIMPANI">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/josiehong/TIMPANI/main/img/timpani-logo-dark@2x.png">
      <img src="https://raw.githubusercontent.com/josiehong/TIMPANI/main/img/timpani-logo-light@2x.png" alt="TIMPANI" width="480">
    </picture>
  </a>
</p>

**Target-Informed Pretraining for Retention-Time Prediction across Chromatographic Conditions**

TIMPANI predicts liquid-chromatography (LC) retention times (RT) for a chromatographic condition that has only ~100–300 labeled compounds, which is the usual case. It meta-learns an initialization over a pool of upstream conditions. The target's own training data anchors this pre-training and re-weights the source tasks by gradient alignment, so the pool leans toward the conditions most relevant to the target. The prediction head is then fine-tuned with the encoder frozen. TIMPANI works with any backbone and needs no per-dataset chromatographic metadata: the RP/HILIC mode label only selects the source pool.

## Repository structure

```
timp/                 Core package: model backbones (GIN, Graphormer-RT, chromatographic encoder),
                      trainers, and training protocols.
scripts/              Run drivers and shell pipelines (run_timp.py, run_screen.sh, ...).
notebook/             Figure and analysis scripts (plot_*.py, analyze_*.py, significance_tests.py).
baselines/            Four external RT baselines (ju2021, wang2023, li2025, stienstra2025).
data/                 RepoRT + METLIN-SMRT (populated by scripts/get_data.sh).
results_*/            Experiment outputs; see doc/RESULTS.md for what each directory produces.
tests/                Unit tests.
doc/                  RUNBOOK.md (experiment commands) and RESULTS.md (outputs per directory).
```

## Installation

TIMPANI requires Python ≥ 3.9, PyTorch, [RDKit](https://www.rdkit.org/), and [DGL](https://www.dgl.ai/). RDKit and DGL have platform-specific installs, so we recommend conda:

```bash
conda create -n timp python=3.10
conda activate timp

# RDKit (conda-forge is the most reliable channel)
conda install -c conda-forge rdkit

# PyTorch and DGL: install the builds matching your CUDA/CPU setup
#   PyTorch: https://pytorch.org/get-started/locally/
#   DGL:     https://www.dgl.ai/pages/start.html

# Remaining Python dependencies + the timp package (editable)
pip install -r requirements.txt
pip install -e .
```

Verify the install with `python -c "import timp"`.

## Quick start

Download five RepoRT datasets (17 MB): the HILIC target 0183 and four HILIC source conditions from other labs.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/michaelwitting/RepoRT.git data/RepoRT
git -C data/RepoRT sparse-checkout set processed_data/{0183,0044,0225,0227,0228}
```

Run a small TIMPANI job on CPU: meta-pre-train on the four sources, then fine-tune on one fold of 0183. It takes about 3 minutes and ends with a line like `[stage2/smoke] fold0: MAE=2.99 MedAE=2.92 R2=0.2871`. With 40 meta-steps and 3 epochs this checks the pipeline, not the paper's accuracy.

```bash
python scripts/run_timp.py -t report0183 --smoke --device -1 \
    --meta_steps 40 --k_support 8 --k_query 8 --max_per_ds 32 --max_tasks 4 --finetune_epochs 3
```

For the paper's setting, download the full data (all of RepoRT and METLIN-SMRT, then build the graphs) and run TIMPANI on one GPU with 5-fold CV and the whole same-mode pool:

```bash
git -C data/RepoRT sparse-checkout disable    # fetch the rest of RepoRT
bash scripts/get_data.sh                       # METLIN-SMRT and molecular graphs
python scripts/compute_pool_exclusion.py       # which pool datasets to exclude per target
python scripts/run_timp.py -t report0183 --device 0 --backbone gin --strategy timpani \
    --align both --meta_steps 4000 --finetune_freeze_encoder \
    --pool_exclusion results_screen/pool_exclusion_mode.json --results_dir results_quickstart
```

Per-fold metrics and a summary go to `results_quickstart/`.

## Usage

[`doc/RUNBOOK.md`](doc/RUNBOOK.md) lists the commands for every experiment, step by step: screening, the TIMPANI benchmark, ablations and the external baselines. [`doc/RESULTS.md`](doc/RESULTS.md) maps each `results_*/` directory to the figure or table it produces, and the plotting and analysis scripts are in `notebook/`.

The experiments added during review (scaffold and compound-disjoint splits, pool-matched controls, and all 36 eligible RepoRT datasets) are in section 7 of the runbook, and `python notebook/revision_stats.py` writes their summary to `results_revision/analysis.md`.

## Citation

```
@article{hong2026timpani,
  author  = {Hong, Yuhui and Tang, Haixu},
  title   = {{TIMPANI}: Target-Informed Pretraining for Retention-Time Prediction across Chromatographic Conditions},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.1101/2025.06.26.661631},
  note    = {Accepted at KDD '27}
}
```

## License

Released under the [Apache License 2.0](LICENSE).
