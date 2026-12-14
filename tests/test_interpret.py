"""F-INT-01/02: матрица вкладов и counterfactual-анализ."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.data import ALL_FEATURES, FEATURES, WindowScaler
from src.interpret import (
    contribution_matrix,
    counterfactual_analysis,
    explain_point,
    torch_predictor,
)


def _frame(points: int = 80) -> pd.DataFrame:
    rng = np.random.default_rng(3)
    df = pd.DataFrame(
        {name: rng.normal(50 + i, 5, points) for i, name in enumerate(ALL_FEATURES)}
    )
    df.insert(0, "timestamp", pd.date_range("2026-01-01", periods=points, freq="1min"))
    df["split"] = "train"
    df["is_anomaly"] = 0
    return df


def _bundle(window: int = 10) -> dict:
    from src.model import build_model

    mean = np.zeros(len(ALL_FEATURES))
    scale = np.ones(len(ALL_FEATURES))
    scaler = WindowScaler(mean=mean, scale=scale)
    model = build_model(
        arch="mlp",
        n_features=len(ALL_FEATURES),
        window=window,
        latent_dim=4,
        hidden_dims=(16, 8),
        dropout=0.0,
    )
    model.eval()
    return {
        "model": model,
        "scaler": scaler,
        "arch": "mlp",
        "window": window,
        "latent_dim": 4,
    }


def test_contribution_matrix_uses_scale() -> None:
    orig = np.array([[1.0, 2.0]])
    recon = np.array([[0.0, 4.0]])
    mean = np.zeros(2)
    scale = np.array([1.0, 2.0])
    matrix = contribution_matrix(orig, recon, mean, scale)
    assert np.allclose(matrix, [[1.0, 1.0]])


def test_counterfactual_finds_injected_feature() -> None:
    window = 6
    features = len(FEATURES)
    rng = np.random.default_rng(0)
    values = rng.normal(0, 1, (window, features))
    target = 4

    def predict(raw: np.ndarray) -> np.ndarray:
        recon = np.asarray(raw, dtype=np.float64).copy()
        recon[..., target] = 0.0  # «модель» не умеет восстанавливать признак
        return recon

    baseline = np.zeros(features)
    result = counterfactual_analysis(
        values, predict, baseline, range(features), top_k=2, labels=FEATURES
    )
    assert result["single"][0]["feature"] == FEATURES[target]
    assert result["single"][0]["reduction_pct"] == pytest.approx(100.0)
    assert result["cumulative"][0]["added"] == FEATURES[target]
    assert result["cumulative"][0]["error_after"] == pytest.approx(0.0, abs=1e-12)
    assert result["best_features"] == [FEATURES[target]]
    assert result["best_reduction_pct"] == pytest.approx(100.0)


def test_explain_point_shapes_and_json() -> None:
    df = _frame(60)
    bundle = _bundle(window=10)
    result = explain_point(
        df,
        torch_predictor(bundle),
        end_index=40,
        window=10,
        mean=np.zeros(len(ALL_FEATURES)),
        scale=np.ones(len(ALL_FEATURES)),
        top_k=3,
    )
    assert len(result["contribution"]) == 10
    assert len(result["contribution"][0]) == len(FEATURES)
    assert len(result["timestamps"]) == 10
    assert len(result["original"][FEATURES[0]]) == 10
    assert set(result["top_features"]) <= set(FEATURES)
    assert result["counterfactual"]["cumulative"]
    assert result["counterfactual"]["best_features"]
    json.dumps(result)  # структура должна быть сериализуемой

    with pytest.raises(ValueError):
        explain_point(
            df, torch_predictor(bundle), end_index=3, window=10,
            mean=np.zeros(len(ALL_FEATURES)), scale=np.ones(len(ALL_FEATURES)),
        )
    with pytest.raises(ValueError):
        explain_point(
            df, torch_predictor(bundle), end_index=10_000, window=10,
            mean=np.zeros(len(ALL_FEATURES)), scale=np.ones(len(ALL_FEATURES)),
        )


def test_baseline_from_train_rows() -> None:
    df = _frame(30)
    df.loc[df.index[-5:], "is_anomaly"] = 1
    df.loc[df.index[-5:], FEATURES[0]] = 999.0
    bundle = _bundle(window=5)
    result = explain_point(
        df,
        torch_predictor(bundle),
        end_index=20,
        window=5,
        mean=np.zeros(len(ALL_FEATURES)),
        scale=np.ones(len(ALL_FEATURES)),
        baseline=None,
    )
    # Медиана нормальных строк не должна «впитать» выброс 999.
    assert result["counterfactual"]["baseline"][FEATURES[0]] < 900
