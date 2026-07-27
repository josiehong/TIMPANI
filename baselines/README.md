# External RT baselines

Reimplementations of four published retention-time (RT) prediction methods, used as comparison
baselines in the TIMPANI study. Each method has its own subdirectory (`config.yaml` + runner);
shared helpers live in `common/` (`data_utils`, `evaluate`, `fingerprint`).

| Directory | Method | Reference | Key idea |
|---|---|---|---|
| `ju2021/` | **DNNpwa** | Ju et al., *Anal. Chem.* 2021 | weighted-autoencoder DNN + transfer learning |
| `wang2023/` | **MDC-ANN** | Wang et al., *J. Chromatogr. B* 2023 | combine molecular representations (MF/MD/MG) |
| `li2025/` | **MDL-TL** | Li et al., *Anal. Chem.* 2025 | chromatographic parameter vector (CPV) |
| `stienstra2025/` | **Graphormer-RT** | Stienstra et al., *Anal. Chem.* 2025 | graph transformer + metadata node |

## Run

```bash
bash baselines/run_all_baselines.sh   # all four, 5-fold CV, seed 42 -> baselines/results/summary.csv
```

Per-method commands are listed below. On the low-data TL-difficult folds, DNNpwa, MDC-ANN, and MDL-TL
frequently diverge (catastrophic R²); Graphormer-RT is the only consistently stable external baseline
and the primary comparison point (see the paper, §5.2 and Appendix B.3).

---

## DNNpwa — `ju2021/`

Ju, Liu, Zheng, Lu, Xu, Lin. "Deep neural network pretrained by weighted autoencoders and transfer
learning for retention time prediction of small molecules." *Analytical Chemistry* 93, 15651–15658 (2021).

A deep network whose layers are initialized by stacked **weighted autoencoders** (mutual-information
feature weighting) pre-trained on METLIN-SMRT, then fine-tuned per target. Molecular descriptors as
input. Independent reimplementation from the paper.

```bash
python baselines/ju2021/run.py -t report0184 --n_folds 5 -s 42 --device 0
```

## MDC-ANN — `wang2023/`

Wang, Zheng, Sheng, Xu, Lin. "Retention time prediction for small samples based on integrating
molecular representations and adaptive network." *Journal of Chromatography B* 1217, 123624 (2023).

Integrates three **molecular representations** — MF (MACCS), MD (Mordred), MG (molecular graph) —
pre-training one size-adaptive MLP per representation subset on SMRT, selecting the target-best
combination, then fine-tuning. No chromatographic metadata. Independent reimplementation; the MG
feature extractor (`gnn_encoder.py`) reimplements the GNN-RT architecture of Yang et al. (2021).

```bash
python baselines/wang2023/run.py -t report0184 --n_folds 5 -s 42 --device 0
```

## MDL-TL — `li2025/`

Li, Dong, Yu, Huang, Liu, Xu, Lin. "Prediction of Retention Time by Combining Multiple Data Sets with
Chromatographic Parameter Vectorization and Transfer Learning." *Analytical Chemistry* 97, 16788–16795 (2025).
Original code: <https://github.com/DLUT-datas/MDL-TL>.

Combines MACCS + Mordred descriptors with a **Chromatographic Parameter Vector (CPV)** — autoencoder
sub-encoders over gradient, eluent, column, and conditions — trains two mode-specific models (RP,
HILIC, leave-target-out) with an adaptive MLP, then fine-tunes per target. Reimplementation following
the authors' repository.

```bash
python baselines/li2025/run.py -t report0184 --n_folds 5 -s 42 --device 0
```

## Graphormer-RT — `stienstra2025/`

Stienstra, Nazdrajić, Hopkins. "From reverse phase chromatography to HILIC: graph transformers power
method-independent machine learning of retention times." *Analytical Chemistry* 97, 4461–4472 (2025).
Original code: <https://github.com/HopkinsLaboratory/Graphormer-RT>.

A graph transformer with a **global chromatography node** that conditions prediction on the recorded
experimental metadata, pre-trained across many RepoRT datasets. We use two mode-matched pre-trained
models (RP, HILIC) over the same source pool as TIMPANI. Reimplementation of the authors'
architecture; our version fills missing metadata fields with physical defaults, whereas the original
zero-fills them (see the main paper, Appendix A.2).

```bash
python baselines/stienstra2025/run.py -s 42 --n_folds 5 --device 0
```
