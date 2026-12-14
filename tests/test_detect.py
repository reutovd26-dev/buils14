"""Тесты модуля обнаружения: порог, оценка, вклад признаков."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from src.data import ALL_FEATURES, FEATURES, WindowScaler, add_time_features
from src.detect import (
    compute_scores,
    compute_scores_with_features,
    select_threshold,
    top_features_labels,
)
from src.model import build_model


def test_select_threshold_auto() -> None:
    scores = np.array([0.01, 0.02, 0.03, 0.9, 1.0])
    labels = np.array([0, 0, 0, 1, 1])
    threshold, method = select_threshold(scores, labels, mode="auto")
    assert method == "auto"
    assert 0.03 < threshold <= 0.9


def test_select_threshold_quantile() -> None:
    rng = np.random.default_rng(0)
    scores = rng.normal(size=1000)
    labels = np.zeros(1000, dtype=int)
    threshold, method = select_threshold(scores, labels, mode="quantile", quantile=0.99)
    assert method == "quantile"
    assert threshold >= np.quantile(scores, 0.99) - 1e-9


def test_top_features_labels() -> None:
    errors = np.array(
        [
            [0.1, 0.5, 0.2],
            [0.9, 0.1, 0.2],
            [np.nan, np.nan, np.nan],
        ]
    )
    labels = top_features_labels(errors, ["a", "b", "c"], top_k=2)
    assert labels[0] == "b;c"
    assert labels[1] == "a;c"
    assert labels[2] == ""


def _tiny_bundle(window: int = 6) -> dict:
    torch.manual_seed(0)
    model = build_model("mlp", n_features=len(ALL_FEATURES), window=window, latent_dim=4, hidden_dims=(8,), dropout=0.0)
    rng = np.random.default_rng(0)
    scaler = WindowScaler().fit(rng.normal(size=(100, window, len(ALL_FEATURES))))
    return {
        "model": model,
        "scaler": scaler,
        "arch": "mlp",
        "window": window,
        "latent_dim": 4,
        "hidden_dims": [8],
        "dropout": 0.0,
    }


def test_compute_scores_with_features_shapes() -> None:
    window = 6
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=20, freq="1min"),
            **{name: np.random.default_rng(i).normal(size=20) for i, name in enumerate(FEATURES)},
        }
    )
    df = add_time_features(df)
    scores, feature_errors = compute_scores_with_features(df, _tiny_bundle(window))
    assert scores.shape == (20,)
    assert feature_errors.shape == (20, len(ALL_FEATURES))
    assert np.isnan(scores[: window - 1]).all()
    assert np.isfinite(scores[window - 1 :]).all()
    assert np.isnan(feature_errors[: window - 1]).all()
    assert (feature_errors[window - 1 :] >= 0).all()


def test_compute_scores_matches_full_version() -> None:
    window = 6
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=20, freq="1min"),
            **{name: np.random.default_rng(i).normal(size=20) for i, name in enumerate(FEATURES)},
        }
    )
    df = add_time_features(df)
    bundle = _tiny_bundle(window)
    scores_only = compute_scores(df, bundle)
    scores, _ = compute_scores_with_features(df, bundle)
    np.testing.assert_allclose(scores_only, scores, equal_nan=True)
