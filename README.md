# TIMPANI

**Target-Informed Pretraining for Retention-Time Prediction across Chromatographic Conditions**

TIMPANI predicts liquid-chromatography (LC) retention times (RT) for a chromatographic condition
that has only ~100–300 labeled compounds, which is the usual case. It meta-learns an initialization
over a pool of upstream conditions. The target's own training data anchors this pre-training and
re-weights the source tasks by gradient alignment, so the pool leans toward the conditions most
relevant to the target. The prediction head is then fine-tuned with the encoder frozen. TIMPANI
works with any backbone and needs no per-dataset chromatographic metadata: the RP/HILIC mode label
only selects the source pool.

On ten RepoRT datasets where conventional transfer learning does poorly (TL R² below 0.8), TIMPANI
raises mean R² from 0.60 to 0.68 (paired Wilcoxon *p* = 0.02). It performs comparably to
Graphormer-RT, which uses chromatographic metadata (0.68 vs. 0.70, *p* = 0.77), and fine-tunes about
34× faster (4 s vs. 138 s per fold).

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

TIMPANI requires Python ≥ 3.9, PyTorch, [RDKit](https://www.rdkit.org/), and
[DGL](https://www.dgl.ai/). RDKit and DGL have platform-specific installs, so we recommend conda:

```bash
conda create -n timpani python=3.10
conda activate timpani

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

## Usage

Prepare the data once:

```bash
bash scripts/get_data.sh            # download RepoRT + METLIN-SMRT into data/
python scripts/preprocess_graph.py  # build molecular graphs
```

[`doc/RUNBOOK.md`](doc/RUNBOOK.md) lists the commands for every experiment, step by step: screening,
the TIMPANI benchmark, ablations and the external baselines. [`doc/RESULTS.md`](doc/RESULTS.md) maps
each `results_*/` directory to the figure or table it produces, and the plotting and analysis
scripts are in `notebook/`.

The experiments added during review (scaffold and compound-disjoint splits, pool-matched controls,
and all 36 eligible RepoRT datasets) are on the
[`reproduce`](https://github.com/josiehong/TIMPANI/tree/reproduce) branch.

## Citation

```
@article{Hong2026timpani,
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
