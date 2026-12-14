"""Тесты динамического порога: причинность, методы, валидация параметров."""
from __future__ import annotations

import numpy as np
import pytest

from config import Config
from src.threshold import (
    ThresholdSettings,
    apply_thresholds,
    compare_methods,
    compute_thresholds,
    ewma_threshold,
    rolling_quantile_threshold,
    rolling_stats_threshold,
    threshold_summary,
)


def test_settings_from_config() -> None:
    cfg = Config()
    cfg.threshold_method = "ewma"
    cfg.threshold_alpha = 0.1
    settings = ThresholdSettings.from_config(cfg)
    assert settings.method == "ewma"
    assert settings.alpha == 0.1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "magic"},
        {"window": 0},
        {"alpha": 0},
        {"quantile": 1.0},
        {"min_periods": 0},
    ],
)
def test_settings_validation(kwargs) -> None:
    with pytest.raises(ValueError):
        ThresholdSettings(**kwargs)


def test_rolling_stats_is_causal() -> None:
    scores = np.ones(100)
    scores[50] = 1000.0  # выброс не должен влиять на собственный порог
    thresholds = rolling_stats_threshold(scores, window=30, k_sigma=3.0, min_periods=5)
    assert np.isnan(thresholds[0])
    assert thresholds[50] < 5.0
    assert thresholds[51] > thresholds[49]


def test_rolling_stats_detects_shift() -> None:
    rng = np.random.default_rng(0)
    normal = rng.normal(1.0, 0.1, 200)
    thresholds = rolling_stats_threshold(normal, window=50, k_sigma=3.0, min_periods=10)
    assert np.nanmean(thresholds) == pytest.approx(1.3, abs=0.1)


def test_ewma_reacts_to_level_change() -> None:
    scores = np.concatenate([np.full(100, 1.0), np.full(100, 5.0)])
    thresholds = ewma_threshold(scores, alpha=0.2, k_sigma=2.0, min_periods=5)
    assert thresholds[50] == pytest.approx(1.0, abs=0.05)
    assert thresholds[-1] > thresholds[50]


def test_rolling_quantile_threshold() -> None:
    scores = np.arange(200, dtype=float)
    thresholds = rolling_quantile_threshold(
        scores, window=50, quantile=0.9, min_periods=50
    )
    value = thresholds[100]
    assert 80 <= value <= 100


def test_compute_thresholds_uses_fallback_on_warmup() -> None:
    scores = np.array([1.0, 2.0, 3.0, 4.0])
    settings = ThresholdSettings(
        method="rolling_stats", window=10, min_periods=3, k_sigma=1.0
    )
    thresholds = compute_thresholds(scores, settings, fallback=2.5)
    assert thresholds[0] == pytest.approx(2.5)
    assert thresholds[-1] != pytest.approx(2.5)


def test_static_threshold_is_constant() -> None:
    settings = ThresholdSettings(method="static")
    thresholds = compute_thresholds(np.array([1.0, 2.0, 3.0]), settings, fallback=0.7)
    np.testing.assert_allclose(thresholds, 0.7)


def test_apply_thresholds_ignores_nan_scores() -> None:
    scores = np.array([0.1, np.nan, 0.9, 0.5])
    predicted = apply_thresholds(scores, np.full(4, 0.5))
    assert predicted.tolist() == [0, 0, 1, 1]


def test_apply_thresholds_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        apply_thresholds([1.0, 2.0], [1.0])


def test_threshold_summary_fields() -> None:
    summary = threshold_summary([1.0, 2.0], np.array([0.5, 1.5]))
    assert summary["min"] == 0.5
    assert summary["max"] == 1.5
    assert summary["last"] == 1.5
    assert summary["points"] == 2


def test_compare_methods_returns_all() -> None:
    scores = np.random.default_rng(1).normal(size=200)
    settings = ThresholdSettings(method="rolling_stats", window=50, min_periods=10)
    result = compare_methods(scores, settings)
    assert {item["method"] for item in result} == {
        "rolling_stats",
        "ewma",
        "rolling_quantile",
    }
    assert all(len(item["thresholds"]) == len(scores) for item in result)
