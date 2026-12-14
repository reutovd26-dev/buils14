"""Тесты алертинга в десктоп-приложении (F-ALR-05).

Проверяют, что desktop_app по умолчанию включает toast-канал, что
карточка «Алерты» работает через те же API, что и в веб-версии, и что
онлайн-детекция /api/detect показывает нативное уведомление по
последней точке аномального эпизода. Runner уведомления подменён —
тесты не требуют GUI.
"""
from __future__ import annotations

import subprocess

import numpy as np
import pandas as pd
import pytest

import desktop_app
from config import Config
from src.alerting import AlertLog, AlertManager, CooldownPolicy, ToastChannel
from src.alerting import toast as toast_mod


class FakeRunner:
    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], timeout: float) -> subprocess.CompletedProcess:
        self.calls.append(list(argv))
        return subprocess.CompletedProcess(argv, 0, "", "")


@pytest.fixture()
def desk_env(tmp_path, monkeypatch):
    cfg = Config()
    cfg.alerting_enabled = True
    cfg.alert_toast_enabled = True
    cfg.alert_routes = ()
    runner = FakeRunner()
    toast = ToastChannel(runner=runner, platform="linux")
    log = AlertLog(tmp_path / "alerts.jsonl")
    manager = AlertManager(
        cfg,
        channels=[toast],
        cooldown=CooldownPolicy(ttl_seconds=900.0),
        log=log,
        clock=lambda: 0.0,
    )
    monkeypatch.setattr(desktop_app, "CONFIG", cfg)
    monkeypatch.setattr(desktop_app, "ALERT_LOG", log)
    monkeypatch.setattr(desktop_app, "ALERT_MANAGER", manager)
    monkeypatch.setattr(desktop_app, "build_channels", lambda config: [toast])
    monkeypatch.setattr(toast_mod.shutil, "which", lambda name: f"/usr/bin/{name}")
    return {
        "cfg": cfg,
        "log": log,
        "runner": runner,
        "manager": manager,
        "client": desktop_app.app.test_client(),
    }


def test_desktop_defaults_include_toast() -> None:
    # модульные значения по умолчанию (до подмен фикстурой)
    assert desktop_app.CONFIG.alerting_enabled is True
    assert desktop_app.CONFIG.alert_toast_enabled is True
    assert "toast" in [c.name for c in desktop_app.ALERT_MANAGER.channels]


def test_desktop_get_alerts(desk_env) -> None:
    response = desk_env["client"].get("/api/alerts")
    assert response.status_code == 200
    data = response.get_json()
    assert data["enabled"] is True
    assert data["channels"] == ["toast"]
    assert data["log"] == []
    assert data["stats"]["total"] == 0


def test_desktop_test_alert_shows_toast(desk_env) -> None:
    client = desk_env["client"]
    first = client.post("/api/alerts/test", json={})
    second = client.post("/api/alerts/test", json={})
    assert first.get_json()["ok"] is True
    assert second.get_json()["ok"] is True  # force обходит cooldown
    assert len(desk_env["runner"].calls) == 2
    argv = desk_env["runner"].calls[0]
    assert argv[0] == "notify-send"
    assert "desktop / test" in argv[-2]
    entries = desk_env["log"].entries()
    assert len(entries) == 2
    assert entries[0]["test"] is True
    assert entries[0]["results"][0]["channel"] == "toast"


def test_desktop_config_and_clear(desk_env) -> None:
    client = desk_env["client"]
    response = client.post(
        "/api/alerts/config",
        json={"cooldown_minutes": 5, "routes": [{"channels": ["toast"]}]},
    )
    assert response.status_code == 200
    assert desk_env["manager"].cooldown.ttl_seconds == 300.0
    assert response.get_json()["routes"][0]["channels"] == ["toast"]
    assert client.post("/api/alerts/config", json={"cooldown_minutes": -5}).status_code == 400
    assert client.post("/api/alerts/config", json={"routes": "x"}).status_code == 400

    client.post("/api/alerts/test", json={})
    cleared = client.post("/api/alerts/clear", json={})
    assert cleared.get_json()["stats"]["total"] == 0
    assert client.get("/api/alerts").get_json()["log"] == []


def _rows(n: int = 5) -> list[dict]:
    base = {name: 1.0 for name in desktop_app.FEATURES}
    stamps = pd.date_range("2026-12-14 12:00", periods=n, freq="1min")
    return [{"timestamp": stamp.isoformat(), **base} for stamp in stamps]


@pytest.fixture()
def fake_model(monkeypatch):
    """Подменяет ONNX-инференс детерминированными оценками."""
    monkeypatch.setattr(desktop_app, "MODEL", {"window": 3})

    def fake_reconstruct(df, batch_size: int = 512):
        n = len(df)
        scores = np.linspace(0.1, 0.9, n)
        errors = np.zeros((n, len(desktop_app.FEATURES)))
        return scores, errors

    monkeypatch.setattr(desktop_app, "onnx_reconstruct", fake_reconstruct)


def test_desktop_detect_triggers_toast(desk_env, fake_model, monkeypatch) -> None:
    # порог 0 → все точки аномальны → один эпизод → один toast по последней точке
    monkeypatch.setitem(desktop_app.STATE, "summary", {"threshold": 0.0})
    response = desk_env["client"].post("/api/detect", json={"rows": _rows()})
    assert response.status_code == 200
    data = response.get_json()
    assert data["alerts"]["dispatched"] == 1
    assert data["alerts"]["sent"] == 1
    assert len(desk_env["runner"].calls) == 1
    body = desk_env["runner"].calls[0][-1]
    assert "0.9" in body  # оценка последней точки эпизода
    entry = desk_env["log"].entries()[0]
    assert entry["source"] == "detect"
    assert entry["status"] == "sent"
    assert entry["score"] == pytest.approx(0.9)
    assert entry["alert"]["top_features"]  # признаки взяты из точки детекции
    assert all(isinstance(name, str) and ";" not in name for name in entry["alert"]["top_features"])


def test_desktop_detect_no_toast_without_anomalies(desk_env, fake_model, monkeypatch) -> None:
    monkeypatch.setitem(desktop_app.STATE, "summary", {"threshold": 1e9})
    response = desk_env["client"].post("/api/detect", json={"rows": _rows()})
    assert response.status_code == 200
    assert response.get_json()["alerts"]["dispatched"] == 0
    assert desk_env["runner"].calls == []


def test_desktop_detect_cooldown_suppresses_repeat(desk_env, fake_model, monkeypatch) -> None:
    monkeypatch.setitem(desktop_app.STATE, "summary", {"threshold": 0.0})
    client = desk_env["client"]
    first = client.post("/api/detect", json={"rows": _rows()}).get_json()
    second = client.post("/api/detect", json={"rows": _rows()}).get_json()
    assert first["alerts"]["sent"] == 1
    assert second["alerts"]["suppressed"] == 1
    assert len(desk_env["runner"].calls) == 1  # повторное уведомление не показано
