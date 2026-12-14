"""Тесты детекции концептуального дрейфа: PSI, KS, структура отчёта."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.drift import (
    detect_dataframe_drift,
    detect_drift,
    ks_two_sample,
    population_stability_index,
)


def test_psi_zero_for_same_distribution() -> None:
    rng = np.random.default_rng(0)
    sample = rng.normal(size=2000)
    psi = population_stability_index(sample, sample)
    assert psi == pytest.approx(0.0, abs=1e-6)


def test_psi_grows_with_shift() -> None:
    rng = np.random.default_rng(1)
    reference = rng.normal(0, 1, 3000)
    slight = rng.normal(0.2, 1, 3000)
    strong = rng.normal(2.0, 1, 3000)
    assert population_stability_index(reference, slight) < population_stability_index(
        reference, strong
    )
    assert population_stability_index(reference, strong) > 0.25


def test_ks_two_sample_detects_shift() -> None:
    rng = np.random.default_rng(2)
    reference = rng.normal(0, 1, 500)
    same = rng.normal(0, 1, 500)
    shifted = rng.normal(1.0, 1, 500)
    stat_same, p_same = ks_two_sample(reference, same)
    stat_shift, p_shift = ks_two_sample(reference, shifted)
    assert p_same > 0.01
    assert p_shift < 0.01
    assert stat_shift > stat_same


def test_detect_drift_report_schema() -> None:
    rng = np.random.default_rng(3)
    reference = rng.normal(1.0, 0.1, 500)
    current = rng.normal(3.0, 0.5, 500)
    report = detect_drift(reference, current)
    assert report["drift_detected"] is True
    assert report["severity"] in ("medium", "high")
    assert report["recommendation"]
    assert set(report["metrics"]) >= {
        "psi",
        "ks_statistic",
        "ks_pvalue",
        "mean_reference",
        "mean_current",
        "mean_shift_pct",
    }
    assert report["window"]["reference_points"] == 500
    assert report["generated_at"]


def test_detect_drift_no_drift() -> None:
    rng = np.random.default_rng(4)
    reference = rng.normal(size=800)
    current = rng.normal(size=800)
    report = detect_drift(reference, current)
    assert report["drift_detected"] is False
    assert report["severity"] in ("none", "low")


def test_detect_drift_insufficient_data() -> None:
    report = detect_drift([1.0, 2.0], [1.0, 2.0], min_points=100)
    assert report["severity"] == "unknown"
    assert report["drift_detected"] is False
    assert "Недостаточно" in report["recommendation"]


def test_detect_drift_feature_breakdown() -> None:
    rng = np.random.default_rng(5)
    reference = {"cpu_percent": rng.normal(30, 2, 300), "memory_mb": rng.normal(500, 10, 300)}
    current = {
        "cpu_percent": rng.normal(70, 4, 300),
        "memory_mb": reference["memory_mb"].copy(),
    }
    report = detect_drift(
        rng.normal(1, 0.1, 300), rng.normal(1, 0.1, 300), reference, current
    )
    names = [item["name"] for item in report["features"]]
    assert names[0] == "cpu_percent"
    assert report["features"][0]["drifted"] is True
    assert report["features"][1]["drifted"] is False


def test_detect_dataframe_drift_uses_split() -> None:
    rng = np.random.default_rng(6)
    timestamps = pd.date_range("2026-01-01", periods=600, freq="1min")
    frame = pd.DataFrame(
        {
            "timestamp": timestamps,
            "score": np.concatenate([rng.normal(1, 0.1, 400), rng.normal(2, 0.2, 200)]),
            "cpu_percent": np.concatenate([rng.normal(30, 2, 400), rng.normal(60, 3, 200)]),
            "split": ["train"] * 200 + ["val"] * 200 + ["test"] * 200,
        }
    )
    report = detect_dataframe_drift(
        frame, ["cpu_percent"], current_tail=200, min_points=50
    )
    assert report["severity"] in ("medium", "high")
    assert report["reference_period"][0].startswith("2026-01-01")
    assert report["current_period"][1].startswith("2026-01-01")


def test_detect_dataframe_drift_empty() -> None:
    report = detect_dataframe_drift(pd.DataFrame(columns=["timestamp", "score"]), [])
    assert report["severity"] == "unknown"
