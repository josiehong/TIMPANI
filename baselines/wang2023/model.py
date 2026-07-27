"""
MDC-ANN model from Wang et al. 2023.

Architecture:
  - Input: concatenation of selected molecular representations
  - Adaptive MLP: input_size → [N, N*0.8, N*0.6, N*0.4, N*0.2] → 1
    where N = 10^(len(str(input_size)) - 1)
  - 3 candidate representations (k=3):
    MF: MACCS fingerprints (166 bits)
    MD: Mordred descriptors (1,156 dim after cleaning)
    MG: Yang 2021 GNN-RT molecular graph vector (25 dim after zero-filtering)
  - Auto-select best combination per target (7 subsets of {MF, MD, MG})

Reference: Wang X et al., J. Chromatogr. B 2023, 1217, 123624.
"""
import math
import torch
import torch.nn as nn


def adaptive_hidden_dims(input_size):
    """
    Compute hidden layer sizes from input_size per Wang 2023 paper.

    N = 10^(len(str(input_size)) - 1)
    Hidden: [N*1.0, N*0.8, N*0.6, N*0.4, N*0.2]
    """
    n_digits = len(str(input_size))
    N = 10 ** (n_digits - 1)
    return [
        max(1, round(N * 1.0)),
        max(1, round(N * 0.8)),
        max(1, round(N * 0.6)),
        max(1, round(N * 0.4)),
        max(1, round(N * 0.2)),
    ]


class AdaptiveMLP(nn.Module):
    """
    Adaptive MLP whose depth and width are determined by input_size.

    Parameters
    ----------
    input_size : int — total input feature dimension
    """

    def __init__(self, input_size):
        super().__init__()
        hidden_dims = adaptive_hidden_dims(input_size)
        layers = []
        prev = input_size
        for h in hidden_dims:
            layers.append(nn.Linear(prev, h))
            layers.append(nn.ReLU())
            prev = h
        self.hidden = nn.Sequential(*layers)
        self.output = nn.Linear(prev, 1)

    def forward(self, x):
        return self.output(self.hidden(x)).squeeze(-1)


# Representation subset names and their feature dims
# (actual dims filled in at preprocessing time)
REPR_NAMES = ["MF", "MD", "MG"]
SUBSETS = [
    ("MF",),
    ("MD",),
    ("MG",),
    ("MF", "MD"),
    ("MF", "MG"),
    ("MD", "MG"),
    ("MF", "MD", "MG"),
]


def concat_reprs(features_dict, subset):
    """
    Concatenate representation arrays for a given subset.

    Parameters
    ----------
    features_dict : dict[str, np.ndarray] — keys: 'MF', 'MD', 'MG'; values: (N, D_i) arrays
    subset        : tuple[str]

    Returns
    -------
    X : np.ndarray shape (N, sum_D_i)
    """
    import numpy as np
    parts = [features_dict[r] for r in subset]
    return np.concatenate(parts, axis=1)
