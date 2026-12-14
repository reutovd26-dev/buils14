"""Приём метрик OpenTelemetry по протоколу OTLP/HTTP (F-ING-02).

Реализована JSON-кодировка OTLP (``Content-Type: application/json``),
которая является штатной альтернативой protobuf в спецификации OTLP/HTTP.
Поддерживаются приборы Gauge, Sum (включая монотонные счётчики),
Histogram и Summary; для гистограмм и сводок используется среднее
``sum / count``.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime, timezone
from typing import Mapping

import pandas as pd

from config import DEFAULT_METRIC_MAPPING, DEFAULT_METRIC_SCALES

from .mapping import INTERNAL_FEATURES, apply_mapping


class OTLPFormatError(ValueError):
    """Некорректный или неподдерживаемый формат OTLP-сообщения."""


_SUPPORTED_KINDS = ("gauge", "sum", "histogram", "summary", "exponentialHistogram")


def _get(data: Mapping, *names, default=None):
    """Достаёт поле по любому из имён (camelCase / snake_case)."""
    for name in names:
        if name in data and data[name] is not None:
            return data[name]
    return default


def _attr_value(attribute: Mapping):
    value = attribute.get("value") or {}
    for key in ("stringValue", "string_value", "intValue", "int_value"):
        if key in value:
            return str(value[key])
    if "doubleValue" in value or "double_value" in value:
        return float(value["doubleValue"] if "doubleValue" in value else value["double_value"])
    if "boolValue" in value or "bool_value" in value:
        return bool(value["boolValue"] if "boolValue" in value else value["bool_value"])
    return ""


def _attributes(items) -> dict:
    result: dict = {}
    for attribute in items or []:
        key = attribute.get("key")
        if key:
            result[str(key)] = _attr_value(attribute)
    return result


def _timestamp_ns(point: Mapping) -> int | None:
    raw = _get(point, "timeUnixNano", "time_unix_nano")
    if raw is None:
        return None
    try:
        return int(raw)
    except (TypeError, ValueError):
        return None


def _point_value(point: Mapping, kind: str) -> float | None:
    if kind in ("histogram", "exponentialHistogram", "summary"):
        total = _get(point, "sum")
        count = _get(point, "count")
        try:
            if total is not None and count not in (None, 0):
                return float(total) / float(count)
        except (TypeError, ValueError):
            return None
        return None
    for key in ("asDouble", "as_double", "asInt", "as_int"):
        if key in point and point[key] is not None:
            try:
                return float(point[key])
            except (TypeError, ValueError):
                return None
    return None


def parse_otlp_payload(
    payload: Mapping | str | bytes,
    mapping: Mapping[str, str] | None = None,
    scales: Mapping[str, float] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Разбирает OTLP ExportMetricsServiceRequest в длинную таблицу.

    Возвращает ``(frame, report)``, где ``frame`` содержит столбцы
    ``timestamp, service, name, internal, value``.
    """
    if isinstance(payload, (str, bytes, bytearray)):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise OTLPFormatError(f"Тело запроса не является JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise OTLPFormatError("Ожидается JSON-объект OTLP")

    mapping = dict(mapping or DEFAULT_METRIC_MAPPING)
    scales = dict(scales or DEFAULT_METRIC_SCALES)

    resource_metrics = _get(payload, "resourceMetrics", "resource_metrics", default=[])
    if not isinstance(resource_metrics, list) or not resource_metrics:
        raise OTLPFormatError(
            "В сообщении нет resourceMetrics — это не OTLP ExportMetricsServiceRequest"
        )

    rows: list[dict] = []
    mapped_metrics: set[str] = set()
    skipped_metrics: set[str] = set()
    counter_keys: set[tuple[str, str]] = set()
    services: set[str] = set()
    total_points = 0

    for resource_metric in resource_metrics:
        resource = resource_metric.get("resource") or {}
        resource_attrs = _attributes(resource.get("attributes"))
        service = str(resource_attrs.get("service.name") or "unknown")
        services.add(service)

        scope_metrics = _get(
            resource_metric, "scopeMetrics", "scope_metrics", default=[]
        )
        for scope_metric in scope_metrics or []:
            for metric in scope_metric.get("metrics") or []:
                name = str(metric.get("name") or "")
                if not name:
                    continue
                internal = mapping.get(name)
                if internal is None or internal not in INTERNAL_FEATURES:
                    skipped_metrics.add(name)
                    continue
                mapped_metrics.add(name)
                scale = float(scales.get(name, 1.0))

                for kind in _SUPPORTED_KINDS:
                    instrument = metric.get(kind)
                    if not instrument:
                        continue
                    is_monotonic = bool(
                        _get(instrument, "isMonotonic", "is_monotonic", default=False)
                    )
                    points = _get(
                        instrument, "dataPoints", "data_points", default=[]
                    ) or []
                    for point in points:
                        timestamp_ns = _timestamp_ns(point)
                        value = _point_value(point, kind)
                        if timestamp_ns is None or value is None:
                            continue
                        total_points += 1
                        rows.append(
                            {
                                "timestamp": pd.to_datetime(timestamp_ns, unit="ns"),
                                "service": service,
                                "name": name,
                                "internal": internal,
                                "value": value * scale,
                            }
                        )
                        if kind == "sum" and is_monotonic:
                            counter_keys.add((service, internal))
                    break  # у метрики заполнен только один тип прибора

    frame = pd.DataFrame(
        rows, columns=["timestamp", "service", "name", "internal", "value"]
    )
    if not frame.empty:
        frame = frame.sort_values("timestamp").reset_index(drop=True)
        if counter_keys:
            frame = _monotonic_to_rate(frame, counter_keys)

    report = {
        "datapoints": int(total_points),
        "rows": int(len(frame)),
        "services": sorted(services),
        "mapped_metrics": sorted(mapped_metrics),
        "skipped_metrics": sorted(skipped_metrics),
        "monotonic_counters": sorted(f"{service}/{metric}" for service, metric in counter_keys),
        "first_timestamp": (
            frame["timestamp"].min().isoformat() if not frame.empty else None
        ),
        "last_timestamp": (
            frame["timestamp"].max().isoformat() if not frame.empty else None
        ),
    }
    return frame, report


def _monotonic_to_rate(
    frame: pd.DataFrame, counter_keys: set[tuple[str, str]]
) -> pd.DataFrame:
    """Переводит кумулятивные счётчики OTLP в интенсивность в секунду."""
    parts: list[pd.DataFrame] = []
    for _, group in frame.groupby(["service", "internal"], sort=False):
        group = group.sort_values("timestamp").copy()
        if (group["service"].iloc[0], group["internal"].iloc[0]) in counter_keys:
            seconds = group["timestamp"].diff().dt.total_seconds()
            delta = group["value"].diff()
            group["value"] = (delta / seconds).clip(lower=0)
            group = group[seconds.notna()]
        parts.append(group)
    if not parts:
        return frame
    result = pd.concat(parts).sort_values("timestamp").reset_index(drop=True)
    return result


class OTLPCollector:
    """Потокобезопасный буфер принятых OTLP-точек."""

    def __init__(self, max_points: int = 200_000):
        self.max_points = max(int(max_points), 1000)
        self._lock = threading.RLock()
        self._frame = pd.DataFrame(
            columns=["timestamp", "service", "name", "internal", "value"]
        )
        self._reports: list[dict] = []
        self._last_received: str | None = None
        self._total_received = 0

    def add_payload(self, payload, mapping=None, scales=None) -> dict:
        frame, report = parse_otlp_payload(payload, mapping=mapping, scales=scales)
        with self._lock:
            self._total_received += report["datapoints"]
            self._last_received = datetime.now(timezone.utc).isoformat(timespec="seconds")
            self._reports.append(report)
            self._reports = self._reports[-50:]
            if not frame.empty:
                combined = pd.concat([self._frame, frame], ignore_index=True)
                if len(combined) > self.max_points:
                    combined = combined.tail(self.max_points).reset_index(drop=True)
                self._frame = combined
        return report

    def frame(self) -> pd.DataFrame:
        with self._lock:
            return self._frame.copy()

    def clear(self) -> None:
        with self._lock:
            self._frame = self._frame.iloc[0:0].copy()
            self._reports.clear()
            self._last_received = None
            self._total_received = 0

    def to_wide(self, mapping=None, scales=None) -> tuple[pd.DataFrame, dict]:
        with self._lock:
            frame = self._frame.copy()
        return apply_mapping(frame, mapping=mapping, scales=scales, agg="sum")

    def stats(self) -> dict:
        with self._lock:
            frame = self._frame
            return {
                "points_buffered": int(len(frame)),
                "datapoints_received": int(self._total_received),
                "batches_received": len(self._reports),
                "last_received": self._last_received,
                "services": sorted(frame["service"].unique().tolist())
                if not frame.empty
                else [],
                "metrics": sorted(frame["internal"].unique().tolist())
                if not frame.empty
                else [],
                "first_timestamp": (
                    frame["timestamp"].min().isoformat() if not frame.empty else None
                ),
                "last_timestamp": (
                    frame["timestamp"].max().isoformat() if not frame.empty else None
                ),
                "last_batch": self._reports[-1] if self._reports else None,
            }
