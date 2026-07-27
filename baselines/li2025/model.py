"""
MDL-TL model from Li et al. 2025.

Architecture:
  Input: MACCS (166) + Mordred (cleaned, ~1,156) + CPV (~48)
  Adaptive MLP: same structure as Wang 2023 (input-driven layer sizes)
  Output: Linear(last_hidden, 1)

Reference: Li Y et al., Anal. Chem. 2025, 97(31), 16788-16795.
           https://github.com/DLUT-datas/MDL-TL
"""
import torch
import torch.nn as nn


def adaptive_hidden_dims(input_size):
    """Same formula as Wang 2023."""
    n_digits = len(str(input_size))
    N = 10 ** (n_digits - 1)
    return [
        max(1, round(N * 1.0)),
        max(1, round(N * 0.8)),
        max(1, round(N * 0.6)),
        max(1, round(N * 0.4)),
        max(1, round(N * 0.2)),
    ]


class MDLModel(nn.Module):
    """
    Multi-Dataset Learning model: MACCS + Mordred + CPV → adaptive MLP → RT.

    Parameters
    ----------
    input_size : int — total input dimension (MF_dim + MD_dim + CPV_dim)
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
