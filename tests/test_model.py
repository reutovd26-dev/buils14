"""Тесты нейросетевых моделей."""
from __future__ import annotations

import pytest
import torch

from src.model import LSTMAutoencoder, MLPAutoencoder, build_model, count_parameters


def test_mlp_autoencoder_output_shape() -> None:
    model = MLPAutoencoder(input_dim=30 * 13, latent_dim=8, hidden_dims=(16, 8), dropout=0.0)
    x = torch.randn(4, 30 * 13)
    out = model(x)
    assert out.shape == x.shape


def test_lstm_autoencoder_output_shape() -> None:
    model = LSTMAutoencoder(n_features=13, latent_dim=8, hidden_dim=16)
    x = torch.randn(4, 30, 13)
    out = model(x)
    assert out.shape == x.shape


def test_build_model_mlp() -> None:
    model = build_model("mlp", n_features=13, window=10, latent_dim=4, hidden_dims=(8,))
    assert isinstance(model, MLPAutoencoder)
    assert count_parameters(model) > 0


def test_build_model_lstm() -> None:
    model = build_model("lstm", n_features=13, window=10, latent_dim=4, hidden_dims=(8,))
    assert isinstance(model, LSTMAutoencoder)


def test_build_model_unknown_arch() -> None:
    with pytest.raises(ValueError, match="Неизвестная архитектура"):
        build_model("cnn", n_features=13, window=10)


def test_model_training_step_reduces_loss() -> None:
    torch.manual_seed(0)
    model = MLPAutoencoder(input_dim=6, latent_dim=2, hidden_dims=(8,), dropout=0.0)
    x = torch.randn(64, 6)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    criterion = torch.nn.MSELoss()
    before = criterion(model(x), x).item()
    for _ in range(30):
        optimizer.zero_grad()
        loss = criterion(model(x), x)
        loss.backward()
        optimizer.step()
    after = criterion(model(x), x).item()
    assert after < before
