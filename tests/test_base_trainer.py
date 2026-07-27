import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from timp.trainer.base_trainer import baseTrainer


def _make_loader(n=10, in_feats=4):
    x = torch.randn(n, in_feats).double()
    y = torch.randn(n, 1).double()
    ds = TensorDataset(x, y)
    return DataLoader(ds, batch_size=n)


def test_inference_shape(mock_model, device):
    trainer = baseTrainer(mock_model.double(), device)
    loader = _make_loader(n=8, in_feats=4)
    mean, std = 0.0, 1.0
    preds = trainer.inference(loader, mean, std)
    assert preds.shape == (8, 1)


def test_inference_denormalized(mock_model, device):
    """Output should be mean + std * model_output (not normalized)."""
    trainer = baseTrainer(mock_model.double(), device)
    loader = _make_loader(n=4, in_feats=4)

    mean, std = 5.0, 2.0
    preds = trainer.inference(loader, mean, std)

    # Recompute raw model output with no grad
    mock_model.eval()
    with torch.no_grad():
        for batch in loader:
            x = batch[0].double()
            raw = mock_model(x).cpu().numpy()

    expected = raw * std + mean
    np.testing.assert_allclose(preds, expected, rtol=1e-5)
