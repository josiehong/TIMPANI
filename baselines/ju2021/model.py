"""
DNNpwa-TL model from Ju et al. 2021.

Architecture:
  1. WeightedAutoencoder (stacked, layer-wise):
     - Each layer: Linear(in → H) + BN+ReLU  →  Linear(H → in)
     - Loss: sum_i lambda_i * (x_hat_i - x_i)^2
             where lambda_i = |MI(x_i, RT)| / sum(|MI|)
             MI computed via sklearn mutual_info_regression
  2. DNN predictor:
     - Hidden layers initialized from AE encoder weights
     - Fine-tune with MSE loss on target dataset

Reference: Ju R et al., Anal. Chem. 2021, 93(47), 15651-15658.
"""
import torch
import torch.nn as nn
import numpy as np


class WeightedAELayer(nn.Module):
    """Single autoencoder layer with MI-based weighted reconstruction loss."""

    def __init__(self, in_dim, hidden_dim):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Linear(hidden_dim, in_dim)

    def forward(self, x):
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return z, x_hat

    def encode(self, x):
        return self.encoder(x)


def weighted_ae_loss(x_hat, x, weights):
    """
    Weighted MSE reconstruction loss.

    Parameters
    ----------
    x_hat   : (B, D) reconstructed input
    x       : (B, D) original input
    weights : (D,) feature weights (lambda_i); broadcast over batch

    Returns
    -------
    scalar loss
    """
    diff2 = (x_hat - x) ** 2              # (B, D)
    weighted = diff2 * weights.unsqueeze(0)  # broadcast: (B, D)
    return weighted.mean()


def compute_mi_weights(X_train, y_train, n_neighbors=3, random_state=42):
    """
    Compute normalized mutual information weights for each feature.

    Parameters
    ----------
    X_train : (N, D) float array — feature matrix
    y_train : (N,) float array — RT values

    Returns
    -------
    weights : (D,) float32 numpy array — normalized to sum to D
    """
    import time
    from sklearn.feature_selection import mutual_info_regression

    # Replace NaN with 0 for MI computation
    X = np.nan_to_num(X_train.astype(np.float64), nan=0.0)
    print(f"    MI regression: {X.shape[0]} samples × {X.shape[1]} features "
          f"(n_neighbors={n_neighbors}) ...", flush=True)
    t0 = time.time()
    mi = mutual_info_regression(X, y_train, n_neighbors=n_neighbors,
                                 random_state=random_state)
    print(f"    MI done in {time.time() - t0:.1f}s", flush=True)
    mi = np.abs(mi)
    total = mi.sum()
    if total < 1e-12:
        weights = np.ones(X_train.shape[1], dtype=np.float32)
    else:
        # Normalize: lambda_i = |MI_i| / sum(|MI|), then scale so sum = D
        weights = (mi / total * X_train.shape[1]).astype(np.float32)
    return weights


class DNNpwa(nn.Module):
    """
    Deep Neural Network pretrained by Weighted Autoencoders.

    Parameters
    ----------
    in_dim       : int — input feature dimension
    hidden_dims  : list[int] — hidden layer sizes, e.g. [512, 256, 128]
    """

    def __init__(self, in_dim, hidden_dims):
        super().__init__()
        dims = [in_dim] + hidden_dims

        # Build encoder (same structure as AE encoders)
        layers = []
        for i in range(len(hidden_dims)):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.BatchNorm1d(dims[i + 1]))
            layers.append(nn.ReLU())
        self.encoder = nn.Sequential(*layers)
        self.output = nn.Linear(hidden_dims[-1], 1)

    def forward(self, x):
        z = self.encoder(x)
        return self.output(z).squeeze(-1)

    def init_from_ae_layers(self, ae_layers):
        """
        Initialize encoder weights from a list of trained WeightedAELayer objects.

        ae_layers : list of WeightedAELayer (one per hidden layer)
        """
        layer_idx = 0
        for ae in ae_layers:
            # Each AE encoder is: Linear + BN + ReLU → 3 modules
            # Our self.encoder is flat: [Linear, BN, ReLU, Linear, BN, ReLU, ...]
            src_linear = ae.encoder[0]
            src_bn = ae.encoder[1]
            tgt_linear = self.encoder[layer_idx * 3]
            tgt_bn = self.encoder[layer_idx * 3 + 1]
            tgt_linear.weight.data.copy_(src_linear.weight.data)
            tgt_linear.bias.data.copy_(src_linear.bias.data)
            tgt_bn.weight.data.copy_(src_bn.weight.data)
            tgt_bn.bias.data.copy_(src_bn.bias.data)
            tgt_bn.running_mean.copy_(src_bn.running_mean)
            tgt_bn.running_var.copy_(src_bn.running_var)
            layer_idx += 1
