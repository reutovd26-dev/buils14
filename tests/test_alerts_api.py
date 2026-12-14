"""Тесты API страницы алертов в дашборде (F-ALR-04).

Проверяют эндпоинты /api/alerts, /api/alerts/config, /api/alerts/test,
/api/alerts/clear, сборку события из строки телеметрии и сквозной триггер
алертов из /api/detect (на реальной модели из models/model.pt).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config import Config
from src.alerting import (
    AlertLog,
    AlertManager,
    Channel,
    ChannelResult,
    CooldownPolicy,
)
from web import app as webapp


class StubChannel(Channel):
    """Канал-заглушка вместо реальной сетевой отправки."""

    name = "webhook"

    def __init__(self) -> None:
        self.sent: list[dict] = []

    def send(self, alert: dict) -> ChannelResult:
        self.sent.append(dict(alert))
        return ChannelResult(self.name, True, "stub")


@pytest.fixture()
def alerts_env(tmp_path, monkeypatch):
    cfg = Config()
    cfg.alerting_enabled = True
    cfg.alert_cooldown_minutes = 15
    cfg.alert_routes = ()
    log = AlertLog(tmp_path / "alerts.jsonl")
    channel = StubChannel()
    manager = AlertManager(
        cfg,
        channels=[channel],
        cooldown=CooldownPolicy(ttl_seconds=900.0),
        log=log,
        clock=lambda: 0.0,
    )
    monkeypatch.setattr(webapp, "CONFIG", cfg)
    monkeypatch.setattr(webapp, "ALERT_LOG", log)
    monkeypatch.setattr(webapp, "ALERT_MANAGER", manager)
    monkeypatch.setattr(webapp, "build_channels", lambda config: [channel])
    return {
        "cfg": cfg,
        "log": log,
        "channel": channel,
        "manager": manager,
        "client": webapp.app.test_client(),
    }


# ---------- GET /api/alerts ----------


def test_get_alerts_snapshot(alerts_env) -> None:
    response = alerts_env["client"].get("/api/alerts")
    assert response.status_code == 200
    data = response.get_json()
    assert data["enabled"] is True
    assert data["channels"] == ["webhook"]
    assert data["routes"] == []
    assert data["cooldown"]["ttl_seconds"] == 900.0
    assert data["log"] == []
    assert data["stats"]["total"] == 0
    assert data["secrets_from_env"] == "TZ_ALERT_*"
    assert "counters" in data


def test_get_alerts_limit(alerts_env) -> None:
    manager = alerts_env["manager"]
    for i in range(3):
        manager.dispatch({"service": f"svc-{i}", "anomaly_type": "reconstruction"})
    client = alerts_env["client"]
    data = client.get("/api/alerts?limit=1").get_json()
    assert len(data["log"]) == 1
    assert data["log"][0]["service"] == "svc-2"
    assert data["stats"]["total"] == 3
    # некорректный limit не роняет эндпоинт
    assert client.get("/api/alerts?limit=abc").status_code == 200


# ---------- POST /api/alerts/config ----------


def test_config_updates_settings(alerts_env) -> None:
    response = alerts_env["client"].post(
        "/api/alerts/config",
        json={
            "enabled": False,
            "cooldown_minutes": 30,
            "routes": [{"services": ["checkout"], "channels": ["webhook"]}],
        },
    )
    assert response.status_code == 200
    cfg = alerts_env["cfg"]
    assert cfg.alerting_enabled is False
    assert cfg.alert_cooldown_minutes == 30
    assert alerts_env["manager"].cooldown.ttl_seconds == 1800.0
    assert len(cfg.alert_routes) == 1
    routes = response.get_json()["routes"]
    assert routes[0]["services"] == ["checkout"]
    assert response.get_json()["enabled"] is False


def test_config_validation(alerts_env) -> None:
    client = alerts_env["client"]
    assert client.post("/api/alerts/config", json={"cooldown_minutes": "abc"}).status_code == 400
    assert client.post("/api/alerts/config", json={"cooldown_minutes": -1}).status_code == 400
    assert client.post("/api/alerts/config", json={"cooldown_minutes": 1441}).status_code == 400
    assert client.post("/api/alerts/config", json={"routes": {"a": 1}}).status_code == 400
    assert client.post("/api/alerts/config", json={"routes": [42]}).status_code == 400
    # настройки не изменились после отказов
    assert alerts_env["cfg"].alert_cooldown_minutes == 15


# ---------- POST /api/alerts/test и /api/alerts/clear ----------


def test_test_alert_force_and_log(alerts_env) -> None:
    client = alerts_env["client"]
    first = client.post("/api/alerts/test", json={})
    second = client.post("/api/alerts/test", json={})
    assert first.status_code == second.status_code == 200
    # force=True обходит cooldown: оба теста доставлены
    assert first.get_json()["ok"] is True
    assert second.get_json()["ok"] is True
    assert len(alerts_env["channel"].sent) == 2
    entries = alerts_env["log"].entries()
    assert len(entries) == 2
    assert all(entry["test"] is True for entry in entries)
    assert all(entry["source"] == "test" for entry in entries)
    assert entries[0]["service"] == "dashboard"
    assert entries[0]["anomaly_type"] == "test"


def test_clear_empties_log(alerts_env) -> None:
    client = alerts_env["client"]
    client.post("/api/alerts/test", json={})
    response = client.post("/api/alerts/clear", json={})
    assert response.status_code == 200
    assert response.get_json()["ok"] is True
    assert response.get_json()["stats"]["total"] == 0
    assert client.get("/api/alerts").get_json()["log"] == []


# ---------- сборка события и триггер из детекции ----------


def test_alert_from_row_defaults() -> None:
    row = pd.Series(
        {
            "timestamp": "2026-12-14T12:00:00",
            "service": np.nan,
            "anomaly_type": None,
            "top_features": "cpu_percent;latency_p95_ms",
            "score": 0.42,
        }
    )
    alert = webapp._alert_from_row(row, threshold=0.17, message="тест")
    assert alert["service"] == "default"
    assert alert["anomaly_type"] == "reconstruction"
    assert alert["top_features"] == ["cpu_percent", "latency_p95_ms"]
    assert alert["score"] == 0.42
    assert alert["threshold"] == 0.17
    assert alert["source"] == "detect"


def test_alert_from_row_values() -> None:
    row = pd.Series(
        {
            "timestamp": "2026-12-14T12:00:00",
            "service": "checkout",
            "anomaly_type": "latency_spike",
            "top_features": "",
            "score": np.nan,
        }
    )
    alert = webapp._alert_from_row(row, threshold=None)
    assert alert["service"] == "checkout"
    assert alert["anomaly_type"] == "latency_spike"
    assert alert["top_features"] == []
    assert alert["score"] is None


def test_dispatch_point_alerts_episode_ends(alerts_env) -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-12-14", periods=4, freq="1min"),
            "service": ["checkout", "checkout", "payments", "payments"],
            "score": [0.5, 0.6, 0.1, 0.7],
        }
    )
    points = [{"p": 1}, {"p": 1}, {"p": 0}, {"p": 1}]
    summary = webapp._dispatch_point_alerts(df, points, threshold=0.2)
    # алерт только по последней точке каждого эпизода: индексы 1 и 3;
    # разные сервисы → cooldown не подавляет второй эпизод
    assert summary["dispatched"] == 2
    assert summary["sent"] == 2
    sent = alerts_env["channel"].sent
    assert len(sent) == 2
    assert sent[0]["score"] == 0.6
    assert sent[1]["score"] == 0.7
    assert [alert["service"] for alert in sent] == ["checkout", "payments"]


def test_dispatch_point_alerts_suppressed(alerts_env) -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-12-14", periods=3, freq="1min"),
            "service": ["checkout"] * 3,
            "score": [0.5, 0.1, 0.6],
        }
    )
    points = [{"p": 1}, {"p": 0}, {"p": 1}]
    summary = webapp._dispatch_point_alerts(df, points, threshold=0.2)
    assert summary["dispatched"] == 2
    assert summary["sent"] == 1
    assert summary["suppressed"] == 1


def test_dispatch_point_alerts_no_anomalies(alerts_env) -> None:
    df = pd.DataFrame({"timestamp": pd.date_range("2026-12-14", periods=2, freq="1min")})
    summary = webapp._dispatch_point_alerts(df, [{"p": 0}, {"p": 0}], threshold=0.2)
    assert summary["dispatched"] == 0
    assert alerts_env["channel"].sent == []
    assert webapp._dispatch_point_alerts(df, [], threshold=0.2)["dispatched"] == 0


def test_dispatch_point_alerts_skips_out_of_range(alerts_env) -> None:
    summary = webapp._dispatch_point_alerts(pd.DataFrame(), [{"p": 1}], threshold=0.2)
    assert summary["skipped"] == 1
    assert summary["dispatched"] == 0


# ---------- сквозной триггер через /api/detect ----------


def _telemetry_rows(n: int = 32) -> list[dict]:
    base = {
        "cpu_percent": 50.0,
        "memory_mb": 760.0,
        "latency_p95_ms": 64.0,
        "request_rate_rps": 112.0,
        "error_rate_pct": 0.4,
        "queue_size": 16.0,
        "disk_io_mbs": 10.0,
        "gc_pause_ms": 7.8,
        "thread_pool_busy_pct": 43.0,
        "network_kb_s": 194.0,
    }
    stamps = pd.date_range("2026-12-14 12:00", periods=n, freq="1min")
    return [{"timestamp": stamp.isoformat(), **base} for stamp in stamps]


def test_detect_endpoint_dispatches_alerts(alerts_env, monkeypatch) -> None:
    # порог 0 → все точки аномальные → один эпизод → один алерт по последней точке
    monkeypatch.setitem(webapp.STATE, "summary", {"threshold": 0.0})
    response = alerts_env["client"].post("/api/detect", json={"rows": _telemetry_rows()})
    assert response.status_code == 200
    data = response.get_json()
    assert data["alerts"]["dispatched"] == 1
    assert data["alerts"]["sent"] == 1
    entries = alerts_env["log"].entries()
    assert len(entries) == 1
    assert entries[0]["source"] == "detect"
    assert entries[0]["service"] == "default"
    assert entries[0]["status"] == "sent"
    assert entries[0]["score"] is not None  # оценка взята из точки детекции
    assert entries[0]["alert"]["top_features"]


def test_detect_endpoint_no_alerts_without_anomalies(alerts_env, monkeypatch) -> None:
    monkeypatch.setitem(webapp.STATE, "summary", {"threshold": 1e9})
    response = alerts_env["client"].post("/api/detect", json={"rows": _telemetry_rows()})
    assert response.status_code == 200
    assert response.get_json()["alerts"]["dispatched"] == 0
    assert alerts_env["log"].entries() == []
