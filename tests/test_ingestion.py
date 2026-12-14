"""Тесты модуля сбора данных: маппинг, ресемплинг, Prometheus, OTLP, CLI."""
from __future__ import annotations

import json
import threading
from datetime import datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
import pytest

import ingest
from config import Config
from src.ingestion import (
    OTLPCollector,
    OTLPFormatError,
    PrometheusClient,
    TimeParseError,
    apply_mapping,
    parse_otlp_payload,
    parse_time,
    resample_to_minute,
    validate_mapping,
)


# ---------------------------------------------------------------------------
# время и маппинг
# ---------------------------------------------------------------------------


def test_parse_time_relative_and_iso() -> None:
    now = datetime(2026, 12, 14, 12, 0, 0)
    assert parse_time("now", now=now) == now
    assert parse_time("-90m", now=now) == now - timedelta(minutes=90)
    assert parse_time("now-2h", now=now) == now - timedelta(hours=2)
    assert parse_time("2026-12-01T10:30:00", now=now) == datetime(2026, 12, 1, 10, 30)
    assert parse_time("2026-12-01T10:30:00Z", now=now) == datetime(2026, 12, 1, 10, 30)


def test_parse_time_invalid() -> None:
    with pytest.raises(TimeParseError):
        parse_time("вчера")


def test_mapping_rejects_unknown_internal() -> None:
    errors = validate_mapping({"foo": "unknown_feature"})
    assert errors and "unknown_feature" in errors[0]


def test_mapping_applies_scale_and_aggregates() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2026-01-01T00:00:00", "2026-01-01T00:00:00", "2026-01-01T00:01:00"]
            ),
            "name": ["system.cpu.utilization", "system.cpu.utilization", "system.memory.usage"],
            "value": [0.4, 0.2, 512 * 1024 * 1024],
        }
    )
    wide, report = apply_mapping(
        frame,
        mapping={
            "system.cpu.utilization": "cpu_percent",
            "system.memory.usage": "memory_mb",
        },
        scales={"system.cpu.utilization": 100.0, "system.memory.usage": 1 / 1024 / 1024},
        agg="sum",
    )
    assert len(wide) == 2
    assert wide.loc[0, "cpu_percent"] == pytest.approx(60.0)
    assert wide.loc[1, "memory_mb"] == pytest.approx(512.0)
    assert report["mapped_metrics"] == [
        "system.cpu.utilization",
        "system.memory.usage",
    ]


def test_mapping_skips_unknown_external_names() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(["2026-01-01T00:00:00"]),
            "name": ["custom.metric"],
            "value": [1.0],
        }
    )
    wide, report = apply_mapping(frame, mapping={"system.cpu.utilization": "cpu_percent"})
    assert wide.empty
    assert report["skipped_metrics"] == ["custom.metric"]


# ---------------------------------------------------------------------------
# ресемплинг
# ---------------------------------------------------------------------------


def _telemetry_frame(minutes: int = 10, step_seconds: int = 60) -> pd.DataFrame:
    timestamps = pd.date_range("2026-01-01", periods=minutes, freq=f"{step_seconds}s")
    values = np.arange(minutes, dtype=float)
    frame = pd.DataFrame({"timestamp": timestamps, "cpu_percent": values})
    frame["service"] = "orders"
    return frame


def test_resample_to_minute_basic() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=6, freq="30s"),
            "cpu_percent": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        }
    )
    result, report = resample_to_minute(frame, features=["cpu_percent"])
    assert report.rows_in == 6
    assert report.rows_out == 3
    assert len(result) == 3
    assert result["cpu_percent"].tolist() == pytest.approx([1.5, 3.5, 5.5])


def test_resample_fills_short_gaps() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2026-01-01T00:00:00", "2026-01-01T00:01:00", "2026-01-01T00:04:00"]
            ),
            "cpu_percent": [10.0, 20.0, 50.0],
        }
    )
    result, report = resample_to_minute(
        frame, method="interpolate", gap_limit=5, features=["cpu_percent"]
    )
    assert len(result) == 5
    assert report.gap_runs == 1
    assert report.largest_gap_minutes == 3.0
    assert report.filled_cells > 0
    assert result["cpu_percent"].isna().sum() == 0


def test_resample_long_gap_uses_median() -> None:
    frame = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(
                ["2026-01-01T00:00:00", "2026-01-01T01:00:00", "2026-01-01T01:01:00"]
            ),
            "cpu_percent": [10.0, 70.0, 90.0],
        }
    )
    result, report = resample_to_minute(
        frame, method="interpolate", gap_limit=2, features=["cpu_percent"]
    )
    assert report.largest_gap_minutes == 60.0
    assert result["cpu_percent"].isna().sum() == 0
    assert (result["cpu_percent"] >= 0).all()


def test_resample_reports_absent_features() -> None:
    frame = _telemetry_frame(5)
    result, report = resample_to_minute(frame, features=["cpu_percent", "network_kb_s"])
    assert "network_kb_s" in report.missing_columns
    assert result["network_kb_s"].isna().all()


# ---------------------------------------------------------------------------
# Prometheus
# ---------------------------------------------------------------------------


class _PrometheusHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - имя задаёт http.server
        parsed = urlparse(self.path)
        if parsed.path == "/api/v1/status/buildinfo":
            self._json({"status": "success", "data": {"version": "2.51.0"}})
            return
        if parsed.path == "/api/v1/query_range":
            params = parse_qs(parsed.query)
            start = float(params["start"][0])
            end = float(params["end"][0])
            step = 60.0
            values = []
            timestamp = start
            index = 0
            while timestamp <= end:
                values.append([timestamp, str(10 + index)])
                timestamp += step
                index += 1
            self._json(
                {
                    "status": "success",
                    "data": {
                        "resultType": "matrix",
                        "result": [
                            {
                                "metric": {"instance": "node-1"},
                                "values": values,
                            }
                        ],
                    },
                }
            )
            return
        self.send_error(404)

    def _json(self, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args) -> None:  # noqa: D102 - глушим логи теста
        return


@pytest.fixture()
def prometheus_server():
    server = ThreadingHTTPServer(("127.0.0.1", 0), _PrometheusHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()


def test_prometheus_test_connection(prometheus_server: str) -> None:
    client = PrometheusClient(prometheus_server, timeout=3)
    result = client.test_connection()
    assert result["ok"] is True
    assert result["version"] == "2.51.0"
    assert result["latency_ms"] >= 0


def test_prometheus_connection_error() -> None:
    client = PrometheusClient("http://127.0.0.1:9", timeout=0.5)
    result = client.test_connection()
    assert result["ok"] is False
    assert "error" in result


def test_prometheus_query_range(prometheus_server: str) -> None:
    client = PrometheusClient(prometheus_server, timeout=3)
    start = datetime(2026, 1, 1, 0, 0)
    end = datetime(2026, 1, 1, 0, 4)
    frame = client.query_range("up", start, end, "60s")
    assert len(frame) == 5
    assert list(frame.columns) == ["timestamp", "value", "series"]
    assert frame["value"].is_monotonic_increasing


def test_ingest_cli_prometheus(prometheus_server: str, tmp_path: Path, monkeypatch) -> None:
    out = tmp_path / "telemetry.csv"
    report = tmp_path / "ingest.json"
    monkeypatch.setattr(ingest, "BASE_DIR", tmp_path)
    code = ingest.main(
        [
            "--source",
            "prometheus",
            "--url",
            prometheus_server,
            "--start=-4m",
            "--out",
            str(out),
            "--report",
            str(report),
            "--queries",
            str(_write_queries(tmp_path)),
            "--allow-missing",
        ]
    )
    assert code == 0
    assert out.exists()
    saved = pd.read_csv(out)
    assert len(saved) >= 5
    assert "timestamp" in saved.columns
    payload = json.loads(report.read_text(encoding="utf-8"))
    assert payload["source"] == "prometheus"


def _write_queries(tmp_path: Path) -> Path:
    path = tmp_path / "queries.json"
    path.write_text(json.dumps({"cpu_percent": "up"}), encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# OTLP
# ---------------------------------------------------------------------------


def _otlp_payload() -> dict:
    return {
        "resourceMetrics": [
            {
                "resource": {
                    "attributes": [
                        {"key": "service.name", "value": {"stringValue": "orders"}}
                    ]
                },
                "scopeMetrics": [
                    {
                        "metrics": [
                            {
                                "name": "system.cpu.utilization",
                                "gauge": {
                                    "dataPoints": [
                                        {
                                            "timeUnixNano": "1767225600000000000",
                                            "asDouble": 0.42,
                                        }
                                    ]
                                },
                            },
                            {
                                "name": "http.server.requests",
                                "sum": {
                                    "isMonotonic": True,
                                    "dataPoints": [
                                        {
                                            "timeUnixNano": "1767225600000000000",
                                            "asInt": "100",
                                        },
                                        {
                                            "timeUnixNano": "1767225660000000000",
                                            "asInt": "160",
                                        },
                                    ],
                                },
                            },
                            {
                                "name": "unknown.metric",
                                "gauge": {"dataPoints": [{"timeUnixNano": "1767225600000000000", "asDouble": 1}]},
                            },
                        ]
                    }
                ],
            }
        ]
    }


def test_otlp_parse_gauge_and_counter() -> None:
    frame, report = parse_otlp_payload(_otlp_payload())
    assert report["services"] == ["orders"]
    assert "system.cpu.utilization" in report["mapped_metrics"]
    assert report["skipped_metrics"] == ["unknown.metric"]
    cpu = frame[frame["internal"] == "cpu_percent"]
    assert cpu["value"].iloc[0] == pytest.approx(42.0)
    requests = frame[frame["internal"] == "request_rate_rps"]
    assert len(requests) == 1  # первый отсчёт кумулятивного счётчика отбрасывается
    assert requests["value"].iloc[0] == pytest.approx(1.0)


def test_otlp_rejects_wrong_payload() -> None:
    with pytest.raises(OTLPFormatError):
        parse_otlp_payload({"foo": "bar"})


def test_otlp_collector_stats_and_clear() -> None:
    collector = OTLPCollector(max_points=1000)
    collector.add_payload(_otlp_payload())
    stats = collector.stats()
    assert stats["points_buffered"] == 2
    assert stats["services"] == ["orders"]
    wide, _ = collector.to_wide()
    assert "cpu_percent" in wide.columns
    collector.clear()
    assert collector.stats()["points_buffered"] == 0


def test_ingest_cli_otlp_file(tmp_path: Path, monkeypatch) -> None:
    payload_path = tmp_path / "otlp.json"
    payload_path.write_text(json.dumps(_otlp_payload()), encoding="utf-8")
    out = tmp_path / "otlp.csv"
    report = tmp_path / "otlp_report.json"
    monkeypatch.setattr(ingest, "BASE_DIR", tmp_path)
    code = ingest.main(
        [
            "--source",
            "otlp",
            "--file",
            str(payload_path),
            "--out",
            str(out),
            "--report",
            str(report),
            "--allow-missing",
        ]
    )
    assert code == 0
    assert out.exists()
    saved = pd.read_csv(out)
    assert saved["cpu_percent"].iloc[0] == pytest.approx(42.0)


def test_config_has_mapping_defaults() -> None:
    cfg = Config()
    assert cfg.metric_mapping["system.cpu.utilization"] == "cpu_percent"
    assert cfg.metric_scales["system.cpu.utilization"] == 100.0
    assert "cpu_percent" in cfg.prometheus_queries
