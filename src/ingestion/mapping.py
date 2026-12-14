"""Маппинг внешних имён метрик во внутренние признаки (F-ING-03).

Внешние источники (Prometheus, OpenTelemetry, самописные агенты) называют
метрики по-своему: ``system.cpu.utilization``, ``node_cpu_seconds_total``
и т.п. Модель же работает с фиксированным набором столбцов из
:mod:`src.data`. Модуль переводит «длинный» формат измерений
(``timestamp, name, value``) в широкую таблицу с внутренними признаками.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping

import pandas as pd

from config import DEFAULT_METRIC_MAPPING, DEFAULT_METRIC_SCALES

# Внутренние признаки дублируются здесь, чтобы модуль сбора данных не тянул
# за собой numpy/pandas-обвязку модели и не создавал циклических импортов.
INTERNAL_FEATURES: tuple[str, ...] = (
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
)

AGGREGATIONS = ("sum", "mean", "max", "min")


class MappingError(ValueError):
    """Ошибка конфигурации маппинга метрик."""


def normalize_mapping(
    mapping: Mapping[str, str] | None = None,
    base: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Возвращает копию маппинга, дополненную значениями по умолчанию."""
    result = dict(base if base is not None else DEFAULT_METRIC_MAPPING)
    if mapping:
        result.update({str(key): str(value) for key, value in mapping.items()})
    return result


def validate_mapping(mapping: Mapping[str, str]) -> list[str]:
    """Проверяет, что все внутренние имена известны модели.

    Возвращает список ошибок (пустой список — конфигурация корректна).
    """
    known = set(INTERNAL_FEATURES)
    errors: list[str] = []
    for external, internal in mapping.items():
        if not external.strip():
            errors.append("пустое внешнее имя метрики")
        if internal not in known:
            errors.append(f"{external!r} → неизвестный признак {internal!r}")
    return errors


def load_mapping_file(path: str | Path) -> dict[str, str]:
    """Читает JSON-файл ``{"external.name": "cpu_percent", ...}``."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise MappingError("Файл маппинга должен содержать JSON-объект")
    mapping = {str(key): str(value) for key, value in data.items()}
    errors = validate_mapping(mapping)
    if errors:
        raise MappingError("; ".join(errors))
    return mapping


def load_scales_file(path: str | Path) -> dict[str, float]:
    """Читает JSON-файл коэффициентов пересчёта единиц."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise MappingError("Файл коэффициентов должен содержать JSON-объект")
    return {str(key): float(value) for key, value in data.items()}


def default_scales() -> dict[str, float]:
    return dict(DEFAULT_METRIC_SCALES)


def apply_mapping(
    frame: pd.DataFrame,
    mapping: Mapping[str, str] | None = None,
    scales: Mapping[str, float] | None = None,
    agg: str = "sum",
) -> tuple[pd.DataFrame, dict]:
    """Преобразует длинный формат измерений в широкую таблицу признаков.

    Параметры
    ---------
    frame:
        Таблица со столбцами ``timestamp``, ``name``, ``value`` и, возможно,
        ``service``.
    mapping:
        Соответствие «внешнее имя → внутренний признак».
    scales:
        Коэффициенты пересчёта единиц по внешнему имени метрики.
    agg:
        Как объединять несколько рядов одной метрики на одной отметке
        времени (``sum`` для счётчиков, ``mean`` для процентов и т.п.).

    Возвращает ``(wide_frame, report)``. В отчёте перечислены
    распознанные и пропущенные метрики.
    """
    if agg not in AGGREGATIONS:
        raise MappingError(f"Неизвестная агрегация {agg!r}: {AGGREGATIONS}")

    mapping = normalize_mapping(mapping)
    errors = validate_mapping(mapping)
    if errors:
        raise MappingError("; ".join(errors))

    required = {"timestamp", "name", "value"}
    missing = required - set(frame.columns)
    if missing:
        raise MappingError(
            "В длинной таблице нет столбцов: " + ", ".join(sorted(missing))
        )
    if frame.empty:
        return pd.DataFrame(columns=["timestamp", *INTERNAL_FEATURES]), {
            "rows": 0,
            "mapped_metrics": [],
            "skipped_metrics": [],
        }

    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data["value"] = pd.to_numeric(data["value"], errors="coerce")
    data = data.dropna(subset=["timestamp", "value"])
    data["name"] = data["name"].astype(str)

    skipped = sorted(set(data["name"]) - set(mapping))
    data = data[data["name"].isin(mapping)]
    data["internal"] = data["name"].map(mapping)
    if scales:
        factors = data["name"].map(scales).astype(float).fillna(1.0)
        data["value"] = data["value"] * factors
    data = data[data["internal"].isin(INTERNAL_FEATURES)]

    if data.empty:
        return pd.DataFrame(columns=["timestamp", *INTERNAL_FEATURES]), {
            "rows": 0,
            "mapped_metrics": [],
            "skipped_metrics": skipped,
        }

    index_columns = ["timestamp"]
    if "service" in data.columns:
        data["service"] = data["service"].fillna("unknown").astype(str)
        index_columns.append("service")

    wide = data.pivot_table(
        index=index_columns,
        columns="internal",
        values="value",
        aggfunc=agg,
    )
    wide = wide.reindex(columns=list(INTERNAL_FEATURES))
    wide = wide.reset_index()
    wide.columns.name = None
    wide = wide.sort_values("timestamp").reset_index(drop=True)

    report = {
        "rows": int(len(data)),
        "mapped_metrics": sorted(data["name"].unique().tolist()),
        "skipped_metrics": skipped,
        "aggregation": agg,
        "missing_features": [
            name for name in INTERNAL_FEATURES if name not in data["internal"].unique()
        ],
    }
    return wide, report
