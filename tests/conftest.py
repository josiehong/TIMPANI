import os
import sys

import torch
import torch.nn as nn
import pytest

# Ensure repository root is on sys.path so tests can import the local package
REPO_ROOT = os.path.dirname(os.path.dirname(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


class MockEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 8)

    def forward(self, x):
        return self.linear(x)

    def reset_parameters(self):
        self.linear.reset_parameters()


class MockDecoder(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Linear(8, 1))


class MockModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = MockEncoder()
        self.decoder = MockDecoder()

    def forward(self, x):
        return self.decoder(self.encoder(x))


@pytest.fixture
def mock_model():
    return MockModel()


@pytest.fixture
def device():
    return torch.device("cpu")
