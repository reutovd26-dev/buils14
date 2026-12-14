"""Работа с данными: загрузка CSV, скользящие окна, масштабирование, разбиение."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

# Признаки телеметрии, с которыми работает модель.
FEATURES = [
    "cpu_percent",
    "memory_mb",
    "latency_p95_ms",
    "request_rate_rps",
    "error_rate_pct",
    "queue_size",
    "disk_io_mbs",
    "gc_pause_ms",
    "thread_pool_busy_pct",
    "network_kb_s",
]

# Календарные признаки: помогают модели отличать «низкий трафик ночью»
# от «низкий трафик из-за сбоя».
TIME_FEATURES = ["hour_sin", "hour_cos", "is_weekend"]
ALL_FEATURES = FEATURES + TIME_FEATURES

SERVICE_COL = "service"
LABEL_COL = "is_anomaly"
TYPE_COL = "anomaly_type"


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Добавляет циклические признаки времени суток и признак выходного дня."""
    hours = df["timestamp"].dt.hour + df["timestamp"].dt.minute / 60.0
    df["hour_sin"] = np.sin(2 * np.pi * hours / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hours / 24.0)
    df["is_weekend"] = (df["timestamp"].dt.day_of_week >= 5).astype(float)
    return df


def load_telemetry(path: str | Path) -> pd.DataFrame:
    """Загружает CSV с телеметрией и приводит его к стандартному виду.

    Обязательные столбцы: timestamp и все признаки из FEATURES.
    Необязательные: is_anomaly (0/1), anomaly_type, service.
    """
    df = pd.read_csv(path)

    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    else:
        df["timestamp"] = pd.date_range("2026-01-01", periods=len(df), freq="1min")

    missing = [col for col in FEATURES if col not in df.columns]
    if missing:
        raise ValueError(
            "В CSV отсутствуют обязательные столбцы: " + ", ".join(missing)
        )

    df = df.sort_values("timestamp", kind="stable")
    # мультисервисные данные: уникальность по (timestamp, service), как в ingestion
    dedup = ["timestamp", SERVICE_COL] if SERVICE_COL in df.columns else ["timestamp"]
    df = df.drop_duplicates(dedup).reset_index(drop=True)
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
    df[FEATURES] = df[FEATURES].ffill().bfill()

    if LABEL_COL not in df.columns:
        df[LABEL_COL] = 0
    df[LABEL_COL] = pd.to_numeric(df[LABEL_COL], errors="coerce").fillna(0).astype(int)

    if TYPE_COL not in df.columns:
        df[TYPE_COL] = ""
    df[TYPE_COL] = df[TYPE_COL].fillna("").astype(str)

    if SERVICE_COL not in df.columns:
        df[SERVICE_COL] = "service-1"

    return add_time_features(df)


def split_time(df: pd.DataFrame, train_frac: float, val_frac: float) -> pd.DataFrame:
    """Добавляет столбец split: train / val / test (строго по времени)."""
    n = len(df)
    i1 = int(round(n * train_frac))
    i2 = int(round(n * (train_frac + val_frac)))
    split = np.array(["train"] * i1 + ["val"] * (i2 - i1) + ["test"] * (n - i2))
    out = df.copy()
    out["split"] = split
    return out


def build_windows(values: np.ndarray, window: int, stride: int = 1) -> np.ndarray:
    """Скользящие окна формы (N, window, n_features)."""
    values = np.asarray(values, dtype=np.float64)
    if len(values) < window:
        return np.empty((0, window, values.shape[1]), dtype=np.float64)
    view = sliding_window_view(values, (window, values.shape[1]))[:, 0]
    return np.ascontiguousarray(view[::stride])


def window_labels(labels: np.ndarray, window: int, stride: int = 1) -> np.ndarray:
    """Метки для каждого окна формы (N, window)."""
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    if len(labels) < window:
        return np.empty((0, window), dtype=np.int64)
    view = sliding_window_view(labels, window)
    return np.ascontiguousarray(view[::stride])


class WindowScaler:
    """Стандартизация признаков: mean/std считаются по нормальным train-окнам."""

    def __init__(self, mean: np.ndarray | None = None, scale: np.ndarray | None = None):
        self.mean_ = mean
        self.scale_ = scale

    def fit(self, X: np.ndarray) -> "WindowScaler":
        flat = X.reshape(-1, X.shape[-1])
        self.mean_ = flat.mean(axis=0)
        self.scale_ = flat.std(axis=0)
        self.scale_[self.scale_ < 1e-8] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean_) / self.scale_
        return np.clip(Z, -8.0, 8.0)

    def to_dict(self) -> dict:
        return {"mean": self.mean_.tolist(), "scale": self.scale_.tolist()}

    @classmethod
    def from_dict(cls, data: dict) -> "WindowScaler":
        return cls(mean=np.array(data["mean"]), scale=np.array(data["scale"]))
