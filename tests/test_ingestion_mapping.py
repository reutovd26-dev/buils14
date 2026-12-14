"""F-ING-03 (покрытие): маппинг внешних имён метрик во внутренние признаки.

Дополняет tests/test_ingestion.py ветками ошибок и файловой конфигурацией:
валидация пустых имён, чтение JSON-файлов маппинга и коэффициентов,
некорректная агрегация, отсутствие столбцов, пустой кадр и кадр только
с невалидными значениями.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

from src.ingestion.mapping import (
    INTERNAL_FEATURES,
    MappingError,
    apply_mapping,
    default_scales,
    load_mapping_file,
    load_scales_file,
    normalize_mapping,
    validate_mapping,
)


def test_validate_mapping_rejects_empty_external_name() -> None:
    errors = validate_mapping({"   ": "cpu_percent"})
    assert any("пустое внешнее имя" in message for message in errors)


def test_normalize_mapping_merges_base_and_overrides() -> None:
    result = normalize_mapping({"b": "memory_mb"}, base={"a": "cpu_percent", "b": "queue_size"})
    assert result == {"a": "cpu_percent", "b": "memory_mb"}
    assert normalize_mapping() == normalize_mapping(None)


def test_load_mapping_file_valid(tmp_path) -> None:
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"node_cpu": "cpu_percent"}), encoding="utf-8")
    assert load_mapping_file(path) == {"node_cpu": "cpu_percent"}


def test_load_mapping_file_rejects_non_object(tmp_path) -> None:
    path = tmp_path / "map.json"
    path.write_text(json.dumps(["node_cpu"]), encoding="utf-8")
    with pytest.raises(MappingError, match="JSON-объект"):
        load_mapping_file(path)


def test_load_mapping_file_rejects_unknown_feature(tmp_path) -> None:
    path = tmp_path / "map.json"
    path.write_text(json.dumps({"node_cpu": "unknown_feature"}), encoding="utf-8")
    with pytest.raises(MappingError, match="неизвестный признак"):
        load_mapping_file(path)


def test_load_scales_file_valid_and_non_object(tmp_path) -> None:
    path = tmp_path / "scales.json"
    path.write_text(json.dumps({"node_cpu": 100.0, "mem": "2"}), encoding="utf-8")
    assert load_scales_file(path) == {"node_cpu": 100.0, "mem": 2.0}
    path.write_text(json.dumps([1, 2]), encoding="utf-8")
    with pytest.raises(MappingError, match="JSON-объект"):
        load_scales_file(path)


def test_default_scales_returns_copy() -> None:
    first = default_scales()
    first["injected"] = 1.0
    assert "injected" not in default_scales()


def test_apply_mapping_rejects_unknown_aggregation() -> None:
    frame = pd.DataFrame({"timestamp": ["2026-12-14"], "name": ["x"], "value": [1.0]})
    with pytest.raises(MappingError, match="Неизвестная агрегация"):
        apply_mapping(frame, agg="median")


def test_apply_mapping_rejects_invalid_mapping() -> None:
    frame = pd.DataFrame({"timestamp": ["2026-12-14"], "name": ["x"], "value": [1.0]})
    with pytest.raises(MappingError, match="неизвестный признак"):
        apply_mapping(frame, mapping={"x": "nope"})


def test_apply_mapping_requires_long_columns() -> None:
    with pytest.raises(MappingError, match="нет столбцов"):
        apply_mapping(pd.DataFrame({"timestamp": ["2026-12-14"], "value": [1.0]}))


def test_apply_mapping_empty_frame_returns_empty_report() -> None:
    frame = pd.DataFrame(columns=["timestamp", "name", "value"])
    wide, report = apply_mapping(frame)
    assert wide.empty
    assert list(wide.columns) == ["timestamp", *INTERNAL_FEATURES]
    assert report == {"rows": 0, "mapped_metrics": [], "skipped_metrics": []}


def test_apply_mapping_drops_invalid_values() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": ["not-a-date", "2026-12-14T12:00"],
            "name": ["cpu", "cpu"],
            "value": [1.0, "not-a-number"],
        }
    )
    wide, report = apply_mapping(frame, mapping={"cpu": "cpu_percent"})
    assert wide.empty
    assert report["rows"] == 0
    assert report["skipped_metrics"] == []


def test_apply_mapping_keeps_service_column() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": ["2026-12-14T12:00", "2026-12-14T12:00"],
            "name": ["cpu", "cpu"],
            "value": [10.0, 20.0],
            "service": ["checkout", None],
        }
    )
    wide, report = apply_mapping(frame, mapping={"cpu": "cpu_percent"}, agg="mean")
    assert "service" in wide.columns
    assert set(wide["service"]) == {"checkout", "unknown"}
    assert wide["cpu_percent"].tolist() == [10.0, 20.0]
    assert report["aggregation"] == "mean"
