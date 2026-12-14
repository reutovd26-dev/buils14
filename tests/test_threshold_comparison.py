"""F-THR-05: сравнение статического и динамических порогов в evaluate.py."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.evaluate import _plot_threshold_comparison, threshold_comparison
from src.threshold import ThresholdSettings


def _frame(points: int = 600, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    timestamps = pd.date_range("2026-01-01", periods=points, freq="1min")
    scores = rng.gamma(shape=2.0, scale=0.001, size=points)
    labels = np.zeros(points, dtype=int)
    labels[200:215] = 1
    labels[400:430] = 1
    scores[200:215] += 0.02
    scores[400:430] += 0.03
    split = np.array(["train"] * 300 + ["val"] * 100 + ["test"] * 200)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "score": scores,
            "is_anomaly": labels,
            "is_anomaly_pred": (scores >= 0.01).astype(int),
            "threshold": 0.01,
            "split": split,
        }
    )


def test_threshold_comparison_rows() -> None:
    data = threshold_comparison(_frame())
    methods = [row["method"] for row in data["methods"]]
    assert methods == ["static", "rolling_stats", "ewma", "rolling_quantile"]
    assert data["points"] == 200
    assert data["anomalies"] == int(_frame()["split"].eq("test").mul(_frame()["is_anomaly"]).sum())
    for row in data["methods"]:
        assert 0.0 <= row["f1"] <= 1.0
        assert row["fp"] >= 0
        assert "false_alarms_per_day" in row
    for values in data["thresholds"].values():
        assert len(values) == data["points"]
        assert np.isfinite(values).all()


def test_threshold_comparison_custom_settings() -> None:
    settings = ThresholdSettings(method="ewma", window=120, alpha=0.2, k_sigma=2.0, min_periods=10)
    data = threshold_comparison(_frame(), settings)
    ewma = next(row for row in data["methods"] if row["method"] == "ewma")
    assert ewma["params"]["alpha"] == pytest.approx(0.2)
    assert ewma["params"]["k_sigma"] == pytest.approx(2.0)


def test_threshold_comparison_plot(tmp_path: Path) -> None:
    out = tmp_path / "threshold_comparison.png"
    data = _plot_threshold_comparison(_frame(), out)
    assert out.exists() and out.stat().st_size > 1000
    assert data["methods"]

    public = {k: v for k, v in data.items() if k not in ("thresholds", "timestamps", "scores", "labels")}
    payload = tmp_path / "threshold_comparison.json"
    payload.write_text(json.dumps(public, ensure_ascii=False), encoding="utf-8")
    loaded = json.loads(payload.read_text(encoding="utf-8"))
    assert loaded["methods"][0]["method"] == "static"


def test_threshold_comparison_without_labels() -> None:
    df = _frame()
    df = df.drop(columns=["is_anomaly"])
    data = threshold_comparison(df)
    assert data["anomalies"] == 0
    assert all(row["f1"] == 0.0 for row in data["methods"])
