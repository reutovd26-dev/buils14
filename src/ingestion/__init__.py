"""Сбор данных из внешних источников: Prometheus, OpenTelemetry, CSV.

Публичный API модуля:

* :class:`PrometheusClient` — клиент Prometheus HTTP API;
* :func:`fetch_prometheus` — снять метрики и привести их к минутной сетке;
* :func:`ingest_otlp_payload` / :func:`ingest_otlp_file` — принять OTLP JSON;
* :class:`OTLPCollector` — буфер для онлайн-приёма;
* :func:`resample_to_minute` — ресемплинг и заполнение пропусков.
"""
from __future__ import annotations

from .mapping import (
    INTERNAL_FEATURES,
    MappingError,
    apply_mapping,
    load_mapping_file,
    load_scales_file,
    normalize_mapping,
    validate_mapping,
)
from .otlp import OTLPCollector, OTLPFormatError, parse_otlp_payload
from .pipeline import (
    IngestError,
    fetch_prometheus,
    finalize_frame,
    ingest_otlp_file,
    ingest_otlp_payload,
    write_csv,
)
from .prometheus import PrometheusClient, PrometheusError, load_queries_file
from .resample import GAP_METHODS, ResampleReport, resample_to_minute
from .timeparse import TimeParseError, format_time, parse_duration, parse_time

__all__ = [
    "GAP_METHODS",
    "INTERNAL_FEATURES",
    "IngestError",
    "MappingError",
    "OTLPCollector",
    "OTLPFormatError",
    "PrometheusClient",
    "PrometheusError",
    "ResampleReport",
    "TimeParseError",
    "apply_mapping",
    "fetch_prometheus",
    "finalize_frame",
    "format_time",
    "ingest_otlp_file",
    "ingest_otlp_payload",
    "load_mapping_file",
    "load_queries_file",
    "load_scales_file",
    "normalize_mapping",
    "parse_duration",
    "parse_otlp_payload",
    "parse_time",
    "resample_to_minute",
    "validate_mapping",
    "write_csv",
]
