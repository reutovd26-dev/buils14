"""Динамическое пороговое решение (F-THR-01, F-THR-02).

Статический порог, подобранный один раз, «стареет» вместе с данными:
сезонность, рост нагрузки и деградация инфраструктуры сдвигают
распределение ошибки реконструкции. Модуль реализует три адаптивных
метода, которые считают порог причинно — только по прошлым точкам:

* ``rolling_stats`` — μ + k·σ в скользящем окне;
* ``ewma`` — экспоненциально сглаженные μ и σ;
* ``rolling_quantile`` — квантиль скользящего окна.

Порог в точке ``t`` использует оценки до ``t-1`` включительно, поэтому
сама проверяемая точка не влияет на собственный порог.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Mapping

import numpy as np
import pandas as pd

METHODS = ("static", "rolling_stats", "ewma", "rolling_quantile")


@dataclass
class ThresholdSettings:
    """Параметры динамического порога (F-THR-02)."""

    method: str = "static"
    window: int = 1440
    k_sigma: float = 3.0
    alpha: float = 0.05
    quantile: float = 0.995
    min_periods: int = 60

    def __post_init__(self) -> None:
        if self.method not in METHODS:
            raise ValueError(
                f"Неизвестный метод порога {self.method!r}; доступны: {METHODS}"
            )
        if self.window < 1:
            raise ValueError("window должен быть >= 1")
        if not 0 < self.alpha <= 1:
            raise ValueError("alpha должен быть в диапазоне (0, 1]")
        if not 0 < self.quantile < 1:
            raise ValueError("quantile должен быть в диапазоне (0, 1)")
        if self.min_periods < 1:
            raise ValueError("min_periods должен быть >= 1")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_config(cls, cfg) -> "ThresholdSettings":
        return cls(
            method=cfg.threshold_method,
            window=cfg.threshold_window,
            k_sigma=cfg.threshold_k_sigma,
            alpha=cfg.threshold_alpha,
            quantile=cfg.threshold_quantile,
            min_periods=cfg.threshold_min_periods,
        )


def _as_series(scores) -> pd.Series:
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    return pd.Series(values, dtype="float64")


def rolling_stats_threshold(
    scores,
    window: int = 1440,
    k_sigma: float = 3.0,
    min_periods: int | None = None,
) -> np.ndarray:
    """Порог μ + k·σ по скользящему окну (причинный, shift(1))."""
    series = _as_series(scores)
    min_periods = min_periods or min(window, 30)
    rolling = series.rolling(window=window, min_periods=min_periods)
    mean = rolling.mean().shift(1)
    std = rolling.std(ddof=0).shift(1)
    return (mean + k_sigma * std).to_numpy(dtype=np.float64)


def ewma_threshold(
    scores,
    alpha: float = 0.05,
    k_sigma: float = 3.0,
    min_periods: int = 60,
) -> np.ndarray:
    """Порог на экспоненциально сглаженных μ и σ (причинный, shift(1))."""
    series = _as_series(scores)
    mean = series.ewm(alpha=alpha, adjust=False, min_periods=min_periods).mean()
    var = series.ewm(alpha=alpha, adjust=False, min_periods=min_periods).var(bias=True)
    return (mean.shift(1) + k_sigma * np.sqrt(var.shift(1))).to_numpy(dtype=np.float64)


def rolling_quantile_threshold(
    scores,
    window: int = 1440,
    quantile: float = 0.995,
    min_periods: int | None = None,
) -> np.ndarray:
    """Квантиль скользящего окна (причинный, shift(1))."""
    series = _as_series(scores)
    min_periods = min_periods or min(window, 30)
    return (
        series.rolling(window=window, min_periods=min_periods)
        .quantile(quantile)
        .shift(1)
        .to_numpy(dtype=np.float64)
    )


def compute_thresholds(
    scores,
    settings: ThresholdSettings,
    fallback: float | None = None,
) -> np.ndarray:
    """Считает порог для каждой точки ряда.

    На участке прогрева (недостаточно истории) используется ``fallback``;
    если он не задан — глобальный квантиль оценок.
    """
    values = np.asarray(scores, dtype=np.float64).reshape(-1)
    finite = values[np.isfinite(values)]
    if fallback is None:
        fallback = float(np.quantile(finite, settings.quantile)) if len(finite) else 0.0

    if settings.method == "static":
        return np.full(len(values), float(fallback), dtype=np.float64)
    if settings.method == "rolling_stats":
        thresholds = rolling_stats_threshold(
            values, settings.window, settings.k_sigma, settings.min_periods
        )
    elif settings.method == "ewma":
        thresholds = ewma_threshold(
            values, settings.alpha, settings.k_sigma, settings.min_periods
        )
    else:
        thresholds = rolling_quantile_threshold(
            values, settings.window, settings.quantile, settings.min_periods
        )

    thresholds = np.where(np.isfinite(thresholds), thresholds, fallback)
    return np.maximum(thresholds, 0.0)


def apply_thresholds(scores, thresholds) -> np.ndarray:
    """Бинарные срабатывания: score >= threshold и score конечно."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    thresholds = np.asarray(thresholds, dtype=np.float64).reshape(-1)
    if scores.shape != thresholds.shape:
        raise ValueError("Размеры scores и thresholds не совпадают")
    return (np.isfinite(scores) & (scores >= thresholds)).astype(np.int64)


def threshold_summary(scores, thresholds) -> dict:
    """Компактная статистика динамического порога для summary.json."""
    values = np.asarray(thresholds, dtype=np.float64)
    finite = values[np.isfinite(values)]
    if not len(finite):
        return {"min": None, "max": None, "mean": None, "last": None, "points": 0}
    return {
        "min": float(finite.min()),
        "max": float(finite.max()),
        "mean": float(finite.mean()),
        "median": float(np.median(finite)),
        "last": float(finite[-1]),
        "points": int(len(finite)),
    }


def thresholds_to_frame(timestamps, thresholds) -> pd.DataFrame:
    """Вспомогательная таблица для графиков и выгрузки."""
    return pd.DataFrame(
        {
            "timestamp": pd.to_datetime(list(timestamps)),
            "threshold": np.asarray(thresholds, dtype=np.float64),
        }
    )


def compare_methods(
    scores,
    settings: ThresholdSettings,
    methods: Mapping[str, dict] | None = None,
) -> list[dict]:
    """Считает пороги несколькими методами — для сравнительного графика."""
    methods = methods or {
        "rolling_stats": {"window": settings.window, "k_sigma": settings.k_sigma},
        "ewma": {"alpha": settings.alpha, "k_sigma": settings.k_sigma},
        "rolling_quantile": {"window": settings.window, "quantile": settings.quantile},
    }
    result: list[dict] = []
    for method, params in methods.items():
        variant = ThresholdSettings(
            method=method,
            window=int(params.get("window", settings.window)),
            k_sigma=float(params.get("k_sigma", settings.k_sigma)),
            alpha=float(params.get("alpha", settings.alpha)),
            quantile=float(params.get("quantile", settings.quantile)),
            min_periods=settings.min_periods,
        )
        values = compute_thresholds(scores, variant)
        result.append(
            {
                "method": method,
                "params": variant.to_dict(),
                "thresholds": values,
                "summary": threshold_summary(scores, values),
            }
        )
    return result
