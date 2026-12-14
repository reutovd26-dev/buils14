"""Тесты модуля src.data: генерация, окна, масштабирование, разбиение."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data import (
    ALL_FEATURES,
    FEATURES,
    WindowScaler,
    add_time_features,
    build_windows,
    split_time,
    window_labels,
)
from src.generator import ANOMALY_TYPES, generate_telemetry


def test_generate_telemetry_shape_and_columns() -> None:
    df = generate_telemetry(days=1, start="2026-01-01", seed=7)
    assert len(df) == 1440
    assert set(FEATURES) <= set(df.columns)
    assert {"timestamp", "is_anomaly", "anomaly_type", "anomaly_id"} <= set(df.columns)
    assert df["is_anomaly"].isin([0, 1]).all()
    assert df["is_anomaly"].sum() > 0


def test_generate_telemetry_reproducible() -> None:
    first = generate_telemetry(days=1, start="2026-01-01", seed=11)
    second = generate_telemetry(days=1, start="2026-01-01", seed=11)
    pd.testing.assert_frame_equal(first, second)


def test_generate_telemetry_anomaly_types() -> None:
    df = generate_telemetry(days=7, start="2026-01-01", seed=3)
    present = set(df.loc[df["is_anomaly"] == 1, "anomaly_type"])
    assert present
    assert present <= set(ANOMALY_TYPES)


def test_build_windows_shape() -> None:
    values = np.arange(100 * 4, dtype=float).reshape(100, 4)
    windows = build_windows(values, window=10, stride=2)
    assert windows.shape == (46, 10, 4)


def test_window_labels_shape() -> None:
    labels = np.zeros(50, dtype=int)
    labels[20:25] = 1
    result = window_labels(labels, window=10, stride=1)
    assert result.shape == (41, 10)
    assert result[:, 0].max() == 1


def test_window_scaler_standardizes() -> None:
    rng = np.random.default_rng(0)
    X = rng.normal(loc=5.0, scale=3.0, size=(200, 8, 13))
    scaler = WindowScaler().fit(X)
    Z = scaler.transform(X)
    flat = Z.reshape(-1, 13)
    assert np.allclose(flat.mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(flat.std(axis=0), 1.0, atol=1e-6)


def test_window_scaler_dict_roundtrip() -> None:
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 6, 13))
    scaler = WindowScaler().fit(X)
    restored = WindowScaler.from_dict(scaler.to_dict())
    np.testing.assert_allclose(scaler.mean_, restored.mean_)
    np.testing.assert_allclose(scaler.scale_, restored.scale_)


def test_split_time_proportions() -> None:
    df = pd.DataFrame({"timestamp": pd.date_range("2026-01-01", periods=140, freq="1min")})
    out = split_time(df, train_frac=0.7, val_frac=0.2)
    counts = out["split"].value_counts().to_dict()
    assert counts["train"] == 98
    assert counts["val"] == 28
    assert counts["test"] == 14


def test_add_time_features() -> None:
    df = pd.DataFrame({"timestamp": pd.to_datetime(["2026-01-05 06:00", "2026-01-05 12:00"])})
    for column in FEATURES:
        df[column] = 0.0
    out = add_time_features(df.copy())
    assert set(ALL_FEATURES) <= set(out.columns)
    assert np.isclose(out["hour_sin"].iloc[1], 0.0, atol=1e-9)
    assert np.isclose(out["hour_cos"].iloc[1], -1.0, atol=1e-9)
