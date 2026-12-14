"""Сквозной конвейер сбора: источник → маппинг → ресемплинг → CSV."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Mapping

import pandas as pd

from config import Config

from .mapping import INTERNAL_FEATURES, MappingError, apply_mapping
from .otlp import parse_otlp_payload
from .prometheus import PrometheusClient, PrometheusError
from .resample import resample_to_minute
from .timeparse import format_time, parse_time


class IngestError(RuntimeError):
    """Ошибка сбора данных, пригодная для показа пользователю."""


def _empty_report(source: str) -> dict:
    return {
        "source": source,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "rows": 0,
        "warnings": [],
    }


def finalize_frame(
    cfg: Config,
    frame: pd.DataFrame,
    service: str | None = None,
    allow_missing: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Приводит широкую таблицу к минутной сетке и проверяет полноту."""
    if frame is None or frame.empty:
        raise IngestError("Источник не вернул ни одной точки")

    if service and "service" not in frame.columns:
        frame = frame.copy()
        frame["service"] = service

    resampled, report = resample_to_minute(
        frame,
        freq=cfg.resample_freq,
        method=cfg.resample_gap_method,
        gap_limit=cfg.resample_gap_limit,
        features=INTERNAL_FEATURES,
    )
    meta = report.to_dict()

    absent = [
        name
        for name in INTERNAL_FEATURES
        if name not in resampled.columns or resampled[name].isna().all()
    ]
    meta["absent_features"] = absent
    if absent and not allow_missing:
        raise IngestError(
            "Источник не содержит обязательных метрик: "
            + ", ".join(absent)
            + ". Настройте маппинг/запросы или используйте --allow-missing."
        )
    if absent:
        meta.setdefault("warnings", []).append(
            "Признаки без данных: " + ", ".join(absent) + " (оставлены NaN)"
        )

    ordered = ["timestamp", *([ "service"] if "service" in resampled.columns else []), *INTERNAL_FEATURES]
    result = resampled[ordered].copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"])
    return result, meta


def fetch_prometheus(
    cfg: Config,
    start: str | datetime | None = None,
    end: str | datetime | None = None,
    step: str | None = None,
    service: str | None = None,
    queries: Mapping[str, str] | None = None,
    allow_missing: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Снимает метрики из Prometheus и возвращает готовый к обучению ряд."""
    end_dt = parse_time(end)
    start_dt = parse_time(start, now=end_dt)
    step_value = step or f"{cfg.prometheus_step_seconds}s"

    client = PrometheusClient(
        base_url=cfg.prometheus_url,
        timeout=cfg.prometheus_timeout,
        bearer_token=cfg.prometheus_bearer_token,
    )
    frame, source_report = client.fetch(
        queries=queries or cfg.prometheus_queries,
        start=start_dt,
        end=end_dt,
        step=step_value,
    )
    if frame.empty:
        raise IngestError(
            "Prometheus не вернул данных за указанный интервал. "
            + "; ".join(source_report.get("warnings", [])[:3])
        )

    result, meta = finalize_frame(cfg, frame, service=service, allow_missing=allow_missing)
    report = {
        **_empty_report("prometheus"),
        "url": cfg.prometheus_url,
        "start": format_time(start_dt),
        "end": format_time(end_dt),
        "step": step_value,
        "rows": int(len(result)),
        "prometheus": source_report,
        "resample": meta,
        "warnings": list(source_report.get("warnings", [])) + meta.get("warnings", []),
    }
    return result, report


def ingest_otlp_payload(
    cfg: Config,
    payload,
    service: str | None = None,
    allow_missing: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Разбирает OTLP-сообщение и приводит его к минутной сетке."""
    try:
        long_frame, parse_report = parse_otlp_payload(
            payload, mapping=cfg.metric_mapping, scales=cfg.metric_scales
        )
    except (ValueError, TypeError) as exc:
        raise IngestError(f"Не удалось разобрать OTLP: {exc}") from exc
    if long_frame.empty:
        raise IngestError(
            "В OTLP-сообщении нет известных метрик. "
            "Известные имена задаются в config.metric_mapping."
        )

    # parse_otlp_payload уже применил коэффициенты единиц к значениям,
    # поэтому здесь масштабирование повторно не выполняется.
    wide, mapping_report = apply_mapping(
        long_frame, mapping=cfg.metric_mapping, agg="sum"
    )
    if service and "service" not in wide.columns:
        wide["service"] = service
    result, meta = finalize_frame(cfg, wide, service=service, allow_missing=allow_missing)
    report = {
        **_empty_report("otlp"),
        "rows": int(len(result)),
        "otlp": parse_report,
        "mapping": mapping_report,
        "resample": meta,
        "warnings": list(meta.get("warnings", [])),
    }
    return result, report


def ingest_otlp_file(
    cfg: Config,
    path: str | Path,
    service: str | None = None,
    allow_missing: bool = False,
) -> tuple[pd.DataFrame, dict]:
    with open(path, encoding="utf-8") as handle:
        payload = json.load(handle)
    report_source = str(path)
    result, report = ingest_otlp_payload(
        cfg, payload, service=service, allow_missing=allow_missing
    )
    report["file"] = report_source
    return result, report


def write_csv(
    frame: pd.DataFrame,
    path: str | Path,
    append: bool = False,
) -> dict:
    """Сохраняет ряд в CSV; при ``append`` объединяет с существующим файлом."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    rows_new = int(len(frame))
    rows_written = rows_new
    if append and target.exists():
        existing = pd.read_csv(target)
        existing["timestamp"] = pd.to_datetime(existing["timestamp"], errors="coerce")
        combined = pd.concat([existing, frame], ignore_index=True)
        subset = ["timestamp"] if "service" not in combined.columns else ["timestamp", "service"]
        combined = (
            combined.dropna(subset=["timestamp"])
            .drop_duplicates(subset=subset, keep="last")
            .sort_values(subset)
            .reset_index(drop=True)
        )
        rows_written = int(len(combined))
        frame = combined
    output = frame.copy()
    output["timestamp"] = output["timestamp"].map(
        lambda value: format_time(pd.Timestamp(value))
    )
    output.to_csv(target, index=False)
    return {
        "path": str(target),
        "rows_written": rows_written,
        "rows_new": rows_new,
        "appended": bool(append and target.exists()),
    }


__all__ = [
    "IngestError",
    "fetch_prometheus",
    "finalize_frame",
    "ingest_otlp_file",
    "ingest_otlp_payload",
    "write_csv",
    "MappingError",
    "PrometheusError",
]
