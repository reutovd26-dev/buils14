"""Нейросетевые модели: MLP-автоэнкодер и LSTM-автоэнкодер."""
from __future__ import annotations

import torch
import torch.nn as nn


class MLPAutoencoder(nn.Module):
    """Полносвязный автоэнкодер, работающий с развёрнутым окном."""

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 8,
        hidden_dims: tuple[int, ...] = (64, 32),
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        dims = [input_dim, *hidden_dims]
        encoder_layers: list[nn.Module] = []
        for i in range(len(dims) - 1):
            encoder_layers += [
                nn.Linear(dims[i], dims[i + 1]),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
        encoder_layers.append(nn.Linear(dims[-1], latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)

        dec_dims = [latent_dim, *reversed(hidden_dims)]
        decoder_layers: list[nn.Module] = []
        for i in range(len(dec_dims) - 1):
            decoder_layers += [
                nn.Linear(dec_dims[i], dec_dims[i + 1]),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
        decoder_layers.append(nn.Linear(dec_dims[-1], input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))


class LSTMAutoencoder(nn.Module):
    """Рекуррентный автоэнкодер: кодирует последовательность в латентный вектор."""

    def __init__(
        self,
        n_features: int,
        latent_dim: int = 8,
        hidden_dim: int = 64,
    ) -> None:
        super().__init__()
        self.encoder_lstm = nn.LSTM(n_features, hidden_dim, batch_first=True)
        self.to_latent = nn.Linear(hidden_dim, latent_dim)
        self.from_latent = nn.Linear(latent_dim, hidden_dim)
        self.decoder_lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, n_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, window, features)
        _, (hidden, _) = self.encoder_lstm(x)
        z = self.to_latent(hidden[-1])
        repeated = self.from_latent(z).unsqueeze(1).repeat(1, x.size(1), 1)
        decoded, _ = self.decoder_lstm(repeated)
        return self.output(decoded)


def build_model(
    arch: str,
    n_features: int,
    window: int,
    latent_dim: int = 8,
    hidden_dims: tuple[int, ...] = (64, 32),
    dropout: float = 0.1,
) -> nn.Module:
    if arch == "mlp":
        return MLPAutoencoder(
            input_dim=n_features * window,
            latent_dim=latent_dim,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )
    if arch == "lstm":
        return LSTMAutoencoder(
            n_features=n_features,
            latent_dim=latent_dim,
            hidden_dim=hidden_dims[0] if hidden_dims else 64,
        )
    raise ValueError(f"Неизвестная архитектура: {arch!r}. Ожидается 'mlp' или 'lstm'.")


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
