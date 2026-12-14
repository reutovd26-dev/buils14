"""Детекция концептуального дрейфа данных (F-THR-03, F-THR-04).

Сравниваются распределение ошибки реконструкции и распределения входных
признаков в эталонном окне и в свежих данных. Используются два
непараметрических критерия:

* PSI (Population Stability Index) — насколько сдвинулись доли попаданий
  в корзины, построенные по эталону;
* двухвыборочный критерий Колмогорова–Смирнова — значимость различия
  функций распределения.

Результат оформлен как структурированный отчёт
``{drift_detected, severity, recommendation, ...}`` для API и журнала.
"""
from __future__ import annotations

from datetime import datetime
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

SEVERITIES = ("none", "low", "medium", "high", "unknown")
RECOMMENDATIONS = {
    "none": "Дрейф не выявлен: продолжайте штатный мониторинг.",
    "low": (
        "Слабый сдвиг распределения: продолжайте наблюдение — "
        "динамический порог адаптируется автоматически."
    ),
    "medium": (
        "Умеренный дрейф: пересчитайте динамический порог; "
        "если сдвиг сохранится, запустите переобучение (retrain.py)."
    ),
    "high": (
        "Выраженный дрейф: переобучите модель на свежих нормальных данных "
        "(retrain.py) и пересчитайте порог — текущая модель может давать "
        "много ложных срабатываний."
    ),
    "unknown": (
        "Недостаточно данных для оценки дрейфа: нужно не менее "
        "min_points наблюдений в каждом окне."
    ),
}


def _finite(values) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    return array[np.isfinite(array)]


def population_stability_index(
    reference,
    current,
    bins: int = 10,
    eps: float = 1e-6,
) -> float:
    """PSI между эталонным и текущим распределением.

    Значения: < 0.1 — сдвига нет, 0.1–0.25 — умеренный, > 0.25 — сильный.
    """
    ref = _finite(reference)
    cur = _finite(current)
    if len(ref) < 2 or len(cur) < 1:
        return 0.0
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges = edges.astype(float)
    edges[0] = -np.inf
    edges[-1] = np.inf
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    ref_share = np.clip(ref_counts / max(ref_counts.sum(), 1), eps, None)
    cur_share = np.clip(cur_counts / max(cur_counts.sum(), 1), eps, None)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def ks_two_sample(reference, current) -> tuple[float, float]:
    """Двухвыборочная статистика Колмогорова–Смирнова и асимптотическое p.

    Реализация не требует SciPy: используется предельное распределение
    Колмогорова с поправкой Стивенса.
    """
    ref = np.sort(_finite(reference))
    cur = np.sort(_finite(current))
    if len(ref) < 2 or len(cur) < 2:
        return 0.0, 1.0
    grid = np.concatenate([ref, cur])
    cdf_ref = np.searchsorted(ref, grid, side="right") / len(ref)
    cdf_cur = np.searchsorted(cur, grid, side="right") / len(cur)
    statistic = float(np.max(np.abs(cdf_ref - cdf_cur)))
    effective_n = np.sqrt(len(ref) * len(cur) / (len(ref) + len(cur)))
    lam = (effective_n + 0.12 + 0.11 / effective_n) * statistic
    if lam <= 0:
        return statistic, 1.0
    total = 0.0
    for k in range(1, 101):
        term = 2 * ((-1) ** (k - 1)) * np.exp(-2 * (k**2) * (lam**2))
        total += term
        if abs(term) < 1e-12:
            break
    pvalue = float(min(max(total, 0.0), 1.0))
    return statistic, pvalue


def _severity(psi: float, pvalue: float, psi_threshold: float, ks_alpha: float) -> str:
    if psi >= 0.25 or (pvalue < ks_alpha / 5 and psi >= psi_threshold):
        return "high"
    if psi >= psi_threshold or pvalue < ks_alpha:
        return "medium"
    if psi >= 0.1:
        return "low"
    return "none"


def detect_drift(
    reference_scores,
    current_scores,
    reference_features: Mapping[str, Iterable[float]] | None = None,
    current_features: Mapping[str, Iterable[float]] | None = None,
    psi_threshold: float = 0.2,
    ks_alpha: float = 0.05,
    min_points: int = 60,
    context: str = "score",
) -> dict:
    """Формирует структурированный отчёт о дрейфе (F-THR-04)."""
    ref = _finite(reference_scores)
    cur = _finite(current_scores)
    report: dict = {
        "drift_detected": False,
        "severity": "unknown",
        "recommendation": RECOMMENDATIONS["unknown"],
        "method": "PSI + two-sample Kolmogorov-Smirnov",
        "context": context,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "window": {
            "reference_points": int(len(ref)),
            "current_points": int(len(cur)),
            "min_points": int(min_points),
        },
        "thresholds": {"psi": float(psi_threshold), "ks_alpha": float(ks_alpha)},
        "metrics": {},
        "features": [],
        "notes": [],
    }
    if len(ref) < min_points or len(cur) < min_points:
        report["notes"].append(
            f"Нужно не менее {min_points} точек в каждом окне; "
            f"получено {len(ref)} и {len(cur)}."
        )
        return report

    psi = population_stability_index(ref, cur)
    ks_stat, ks_pvalue = ks_two_sample(ref, cur)
    mean_ref = float(ref.mean())
    mean_cur = float(cur.mean())
    std_ref = float(ref.std(ddof=0))
    std_cur = float(cur.std(ddof=0))
    mean_shift_pct = (
        float((mean_cur - mean_ref) / mean_ref * 100.0) if abs(mean_ref) > 1e-12 else 0.0
    )
    severity = _severity(psi, ks_pvalue, psi_threshold, ks_alpha)

    report.update(
        {
            "drift_detected": severity in ("medium", "high"),
            "severity": severity,
            "recommendation": RECOMMENDATIONS[severity],
            "metrics": {
                "psi": round(psi, 6),
                "ks_statistic": round(ks_stat, 6),
                "ks_pvalue": round(ks_pvalue, 8),
                "mean_reference": round(mean_ref, 6),
                "mean_current": round(mean_cur, 6),
                "mean_shift_pct": round(mean_shift_pct, 2),
                "std_reference": round(std_ref, 6),
                "std_current": round(std_cur, 6),
                "std_ratio": round(std_cur / std_ref, 4) if std_ref > 1e-12 else None,
            },
        }
    )

    if reference_features is not None and current_features is not None:
        features: list[dict] = []
        for name in reference_features:
            if name not in current_features:
                continue
            ref_values = _finite(reference_features[name])
            cur_values = _finite(current_features[name])
            if len(ref_values) < 2 or len(cur_values) < 2:
                continue
            item_psi = population_stability_index(ref_values, cur_values)
            item_ks, item_p = ks_two_sample(ref_values, cur_values)
            features.append(
                {
                    "name": name,
                    "psi": round(item_psi, 6),
                    "ks_statistic": round(item_ks, 6),
                    "ks_pvalue": round(item_p, 8),
                    "drifted": bool(
                        item_psi >= psi_threshold or item_p < ks_alpha
                    ),
                }
            )
        features.sort(key=lambda item: item["psi"], reverse=True)
        report["features"] = features
        drifted = [item["name"] for item in features if item["drifted"]]
        if drifted:
            report["notes"].append(
                "Наибольший сдвиг по признакам: " + ", ".join(drifted[:5])
            )
    return report


def detect_dataframe_drift(
    frame: pd.DataFrame,
    feature_names: Iterable[str],
    reference_tail: int = 1440,
    current_tail: int = 1440,
    score_column: str = "score",
    min_points: int = 60,
    psi_threshold: float = 0.2,
    ks_alpha: float = 0.05,
) -> dict:
    """Сравнивает «прошлое» и «свежее» окна готового ряда детекций.

    Текущее окно — последние ``current_tail`` точек, эталон — до него
    (не более ``reference_tail`` точек). Если в кадре есть столбец
    ``split``, эталоном считается train+val, а текущим — test.
    """
    if frame is None or frame.empty:
        return detect_drift([], [], min_points=min_points)
    data = frame
    if "timestamp" in data.columns:
        data = data.sort_values("timestamp")

    current = data.tail(current_tail)
    before = data.iloc[: len(data) - len(current)]
    if "split" in data.columns and (data["split"] == "test").any():
        reference = data[data["split"].isin(["train", "val"])].tail(reference_tail)
    else:
        reference = before.tail(reference_tail)

    if score_column not in data.columns:
        return detect_drift([], [], min_points=min_points)

    ref_scores = reference[score_column].to_numpy(dtype=np.float64)
    cur_scores = current[score_column].to_numpy(dtype=np.float64)
    features_ref = {
        name: reference[name].to_numpy(dtype=np.float64)
        for name in feature_names
        if name in reference.columns
    }
    features_cur = {
        name: current[name].to_numpy(dtype=np.float64)
        for name in feature_names
        if name in current.columns
    }
    report = detect_drift(
        ref_scores,
        cur_scores,
        reference_features=features_ref,
        current_features=features_cur,
        psi_threshold=psi_threshold,
        ks_alpha=ks_alpha,
        min_points=min_points,
    )
    if "timestamp" in data.columns:
        report["reference_period"] = [
            str(reference["timestamp"].min()) if len(reference) else None,
            str(reference["timestamp"].max()) if len(reference) else None,
        ]
        report["current_period"] = [
            str(current["timestamp"].min()) if len(current) else None,
            str(current["timestamp"].max()) if len(current) else None,
        ]
    return report
