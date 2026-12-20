<p align="center">
  <a href="https://github.com/josiehong/TIMPANI">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/josiehong/TIMPANI/main/img/timpani-logo-dark@2x.png">
      <img src="https://raw.githubusercontent.com/josiehong/TIMPANI/main/img/timpani-logo-light@2x.png" alt="TIMPANI" width="480">
    </picture>
  </a>
</p>

**Target-Informed Pretraining for Retention-Time Prediction across Chromatographic Conditions**

TIMPANI predicts liquid-chromatography (LC) retention times (RT) for target conditions with limited labeled data. It meta-trains an initialization across a pool of source conditions, then adapts that initialization to the target. The optional aligned workflow uses the target training fold to weight relevant source tasks. Supported backbones include a metadata-aware Graphormer and metadata-free GNNs; encoder freezing during adaptation is configurable. The RP/HILIC mode selects the source pool.

## Repository structure

```
timp/                  Reusable package code: data utilities, molecular models, training,
                       target adaptation, and experiment orchestration (runner.py).
scripts/               Stable command-line entry points and data-preparation tools.
tests/                 Pytest unit tests and an optional data-dependent integration smoke test.
baselines/             External RT baselines and their shared utilities.
notebook/              Analysis and figure-generation scripts.
doc/                   Experiment runbook and results-directory guide.
data/, results_*/      Local inputs and generated outputs; see the runbook and results guide.
```

The `timp` package contains reusable implementation and workflow code. `scripts/run_timp.py`
remains the stable command-line entry point and delegates to `timp.runner`. Automated tests and
local integration checks live in `tests/` and do not form a runtime dependency of the package.

## Installation

TIMPANI requires Python ≥ 3.9, PyTorch and [RDKit](https://www.rdkit.org/). RDKit installs most reliably with conda:

```bash
conda create -n timp python=3.10
conda activate timp

# RDKit (conda-forge is the most reliable channel)
conda install -c conda-forge rdkit

# PyTorch: install the build matching your CUDA/CPU setup
#   https://pytorch.org/get-started/locally/

# Remaining Python dependencies + the timp package (editable)
pip install -r requirements.txt
pip install -e ".[test]"
```

Verify the package import with `python -c "import timp"`. Run the unit tests with
`python -m pytest`. The data-dependent adaptation check is skipped unless
`TIMP_SMOKE_TARGET` and `TIMP_SMOKE_CHECKPOINT` point to a local target and compatible checkpoint.
To enable it, run `TIMP_SMOKE_TARGET=report0183 TIMP_SMOKE_CHECKPOINT=checkpoints_timp/<checkpoint>.pt python -m pytest tests/test_timp_integration.py`.

## Quick start

Download five RepoRT datasets (17 MB): the HILIC target 0183 and four HILIC source conditions from other labs.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/michaelwitting/RepoRT.git data/RepoRT
git -C data/RepoRT sparse-checkout set processed_data/{0183,0044,0225,0227,0228}
```

Run a small TIMPANI job on CPU: meta-train on the four sources, then adapt on one held-out fold of 0183. With 40 meta-steps and 3 fine-tuning epochs, this is a quick pipeline check, not an accuracy benchmark.

```bash
python scripts/run_timp.py -t report0183 --n_folds 1 --device -1 \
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

[`doc/RUNBOOK.md`](doc/RUNBOOK.md) lists the commands for every experiment in the order of the paper, from data download to the leakage checks. [`doc/RESULTS.md`](doc/RESULTS.md) says which script writes each output folder and what it is used for. The plotting and analysis scripts are in `notebook/`.

## Acknowledgements

TIMPANI's backbones build on earlier models and code:

- **GIN.** `timp/models/gnn.py` implements the graph isomorphism network [1] in plain PyTorch. The atom and bond features (`scripts/preprocess_graph.py`, `timp/models/gnn_features.py`) are those of Kwon et al. [2] ([seokhokang/retention_time_gnn](https://github.com/seokhokang/retention_time_gnn)), who pre-train a GIN on METLIN-SMRT and fine-tune it on the target, the setup of our TL baseline.
- **Graphormer-RT.** `timp/models/graphormer_rt.py`, `graphormer_features.py` and `chrom_encoder.py` reimplement Graphormer-RT [3] ([HopkinsLaboratory/Graphormer-RT](https://github.com/HopkinsLaboratory/Graphormer-RT)), which extends Graphormer [4].

The external baselines and their sources are listed in [`baselines/README.md`](baselines/README.md).

1. K. Xu, W. Hu, J. Leskovec, S. Jegelka. How Powerful are Graph Neural Networks? *ICLR* 2019.
2. Y. Kwon, H. Kwon, J. Han, M. Kang, J.-Y. Kim, D. Shin, Y.-S. Choi, S. Kang. Retention Time Prediction through Learning from a Small Training Data Set with a Pretrained Graph Neural Network. *Analytical Chemistry* 95(47), 17273–17283 (2023). [doi:10.1021/acs.analchem.3c03177](https://doi.org/10.1021/acs.analchem.3c03177)
3. C. M. K. Stienstra, E. Nazdrajić, W. S. Hopkins. From Reverse Phase Chromatography to HILIC: Graph Transformers Power Method-Independent Machine Learning of Retention Times. *Analytical Chemistry* 97(8), 4461–4472 (2025). [doi:10.1021/acs.analchem.4c05859](https://doi.org/10.1021/acs.analchem.4c05859)
4. C. Ying, T. Cai, S. Luo, S. Zheng, G. Ke, D. He, Y. Shen, T.-Y. Liu. Do Transformers Really Perform Bad for Graph Representation? *NeurIPS* 2021.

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
