"""Тесты расчёта метрик качества."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.metrics import (
    adjusted_point_metrics,
    classification_metrics,
    event_metrics,
    event_spans,
    predicted_episodes,
)


def test_classification_metrics_perfect() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.9, 0.8])
    metrics = classification_metrics(y_true, y_pred, scores)
    assert metrics["tp"] == 2 and metrics["fp"] == 0 and metrics["fn"] == 0
    assert metrics["f1"] == 1.0
    assert metrics["roc_auc"] == 1.0


def test_classification_metrics_errors() -> None:
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([1, 0, 0, 0])
    scores = np.array([0.9, 0.1, 0.2, 0.3])
    metrics = classification_metrics(y_true, y_pred, scores)
    assert metrics["tp"] == 0
    assert metrics["fp"] == 1
    assert metrics["fn"] == 2
    assert metrics["f1"] == 0.0


def test_event_spans_consecutive_points() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=10, freq="1min"),
            "is_anomaly": [0, 1, 1, 0, 0, 1, 0, 0, 0, 0],
            "anomaly_type": ["", "a", "a", "", "", "b", "", "", "", ""],
        }
    )
    events = event_spans(df)
    assert len(events) == 2
    assert events[0]["type"] == "a"
    assert events[1]["type"] == "b"


def test_adjusted_point_metrics_excludes_tail() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=20, freq="1min"),
            "is_anomaly": [0] * 5 + [1] * 2 + [0] * 13,
            "is_anomaly_pred": [0] * 5 + [1] * 2 + [0] * 13,
            "score": [0.1] * 5 + [0.9] * 2 + [0.1] * 13,
        }
    )
    metrics = adjusted_point_metrics(df, window=3)
    assert metrics["tp"] == 2
    assert metrics["fp"] == 0
    assert metrics["points_excluded"] == 3


def test_predicted_episodes_merges_small_gaps() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=12, freq="1min"),
            "is_anomaly_pred": [0, 1, 1, 0, 1, 1, 0, 0, 0, 0, 0, 0],
            "score": [0.0, 0.5, 0.6, 0.0, 0.7, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        }
    )
    episodes = predicted_episodes(df, gap_minutes=2, min_points=1)
    assert len(episodes) == 1
    assert episodes[0]["points"] == 4


def test_event_metrics_counts() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=20, freq="1min"),
            "is_anomaly": [0] * 5 + [1] * 3 + [0] * 12,
            "is_anomaly_pred": [0] * 5 + [1] * 3 + [0] * 12,
            "score": [0.1] * 5 + [0.9] * 3 + [0.1] * 12,
        }
    )
    metrics = event_metrics(df, window=3)
    assert metrics["total_events"] == 1
    assert metrics["detected_events"] == 1
    assert metrics["mean_delay_min"] == 0.0
    assert metrics["false_alarm_episodes"] == 0
