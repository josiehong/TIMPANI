from abc import ABC
import torch.nn as nn


class TimpCompatibleModel(ABC):
    """
    Model must expose `encoder` and `decoder` as named nn.Module submodules.
    - encoder: updated in outer (meta) loop
    - decoder: adapted in inner loop; must support reset_parameters()
    - forward(*inputs) -> tensor of shape (B, n_tasks)
    """

    encoder: nn.Module
    decoder: nn.Module
