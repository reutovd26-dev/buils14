"""F-MSV-03: POST /api/detect с параметром service → роутинг на модель.

Веб-версия (PyTorch-чекпоинты) и десктоп (ONNX): своя модель сервиса,
fallback на default (F-MSV-02), валидация имени, кэш моделей, проброс
сервиса в алерты.
"""
from __future__ import annotations

import shutil

import pandas as pd
import pytest

import desktop_app
from config import Config
from src.alerting import AlertLog, AlertManager, Channel, ChannelResult, CooldownPolicy
from web import app as webapp


def _rows(n: int = 32) -> list[dict]:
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


class StubChannel(Channel):
    name = "webhook"

    def __init__(self) -> None:
        self.sent: list[dict] = []

    def send(self, alert: dict) -> ChannelResult:
        self.sent.append(dict(alert))
        return ChannelResult(self.name, True, "stub")


def _alerts_env(monkeypatch, module, tmp_path):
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
    monkeypatch.setattr(module, "CONFIG", cfg)
    monkeypatch.setattr(module, "ALERT_LOG", log)
    monkeypatch.setattr(module, "ALERT_MANAGER", manager)
    monkeypatch.setattr(module, "build_channels", lambda config: [channel])
    return {"log": log, "channel": channel, "client": module.app.test_client()}


# ---------- web: PyTorch-чекпоинты ----------


@pytest.fixture()
def web_client(monkeypatch):
    monkeypatch.setattr(webapp, "_SERVICE_MODELS", {})
    return webapp.app.test_client()


def test_web_detect_default_service(web_client) -> None:
    response = web_client.post("/api/detect", json={"rows": _rows()})
    assert response.status_code == 200
    data = response.get_json()
    assert data["service"] == "default"
    assert data["model_service"] == "default"
    assert data["fallback"] is False
    assert len(data["points"]) == 32


def test_web_detect_unknown_service_falls_back(web_client) -> None:
    response = web_client.post(
        "/api/detect", json={"rows": _rows(), "service": "checkout"}
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["service"] == "checkout"
    assert data["model_service"] == "default"
    assert data["fallback"] is True
    assert any(point["s"] is not None for point in data["points"])


def test_web_detect_service_query_param(web_client) -> None:
    response = web_client.post("/api/detect?service=payments", json={"rows": _rows()})
    assert response.status_code == 200
    assert response.get_json()["service"] == "payments"
    assert response.get_json()["fallback"] is True


@pytest.mark.parametrize("bad", ["../etc", "a/b", "history", ".hidden"])
def test_web_detect_invalid_service(web_client, bad: str) -> None:
    response = web_client.post("/api/detect", json={"rows": _rows(), "service": bad})
    assert response.status_code == 400
    assert "error" in response.get_json()


def test_web_detect_own_service_model(web_client, tmp_path, monkeypatch) -> None:
    models = tmp_path / "models"
    (models / "checkout").mkdir(parents=True)
    shutil.copy2(webapp.MODELS_DIR / "model.pt", models / "checkout" / "model.pt")
    # сайдкар метаданных обязателен: load_checkpoint берёт arch/window/scaler из него
    shutil.copy2(
        webapp.MODELS_DIR / "model_meta.json", models / "checkout" / "model_meta.json"
    )
    monkeypatch.setattr(webapp, "MODELS_DIR", models)
    response = web_client.post(
        "/api/detect", json={"rows": _rows(), "service": "checkout"}
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["fallback"] is False
    assert data["model_service"] == "checkout"


def test_web_service_model_cached(web_client, tmp_path, monkeypatch) -> None:
    models = tmp_path / "models"
    (models / "checkout").mkdir(parents=True)
    shutil.copy2(webapp.MODELS_DIR / "model.pt", models / "checkout" / "model.pt")
    # сайдкар метаданных обязателен: load_checkpoint берёт arch/window/scaler из него
    shutil.copy2(
        webapp.MODELS_DIR / "model_meta.json", models / "checkout" / "model_meta.json"
    )
    monkeypatch.setattr(webapp, "MODELS_DIR", models)
    first = web_client.post("/api/detect", json={"rows": _rows(), "service": "checkout"})
    assert first.status_code == 200

    def _no_reload(path):
        raise AssertionError("модель должна браться из кэша")

    monkeypatch.setattr(webapp, "load_model_bundle", _no_reload)
    second = web_client.post("/api/detect", json={"rows": _rows(), "service": "checkout"})
    assert second.status_code == 200
    assert webapp._get_model("checkout") is webapp._SERVICE_MODELS["checkout"]


def test_web_detect_alert_carries_service(tmp_path, monkeypatch) -> None:
    env = _alerts_env(monkeypatch, webapp, tmp_path)
    monkeypatch.setattr(webapp, "_SERVICE_MODELS", {})
    monkeypatch.setitem(webapp.STATE, "summary", {"threshold": 0.0})
    response = env["client"].post(
        "/api/detect", json={"rows": _rows(), "service": "checkout"}
    )
    assert response.status_code == 200
    assert response.get_json()["alerts"]["sent"] == 1
    entries = env["log"].entries()
    assert len(entries) == 1
    assert entries[0]["service"] == "checkout"  # сервис запроса, не fallback-модели
    assert entries[0]["alert"]["service"] == "checkout"


def test_web_detect_no_model_503(web_client, tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(webapp, "MODEL_PATH", tmp_path / "missing.pt")
    monkeypatch.setattr(webapp, "_MODEL_BUNDLE", None)
    monkeypatch.setattr(webapp, "MODELS_DIR", tmp_path / "empty")
    response = web_client.post("/api/detect", json={"rows": _rows()})
    assert response.status_code == 503


def test_web_get_model_backward_compatible() -> None:
    bundle = webapp._get_model()
    assert "window" in bundle and "model" in bundle
    assert webapp._get_model(None) is bundle
    assert webapp._get_model("default") is bundle


# ---------- desktop: ONNX ----------


@pytest.fixture()
def desk_client(tmp_path, monkeypatch):
    models = tmp_path / "models"
    default = models / "default"
    default.mkdir(parents=True)
    src = desktop_app.MODELS_DIR / "default"
    shutil.copy2(src / "model.onnx", default / "model.onnx")
    shutil.copy2(src / "model_onnx.json", default / "model_onnx.json")
    monkeypatch.setattr(desktop_app, "MODELS_DIR", models)
    monkeypatch.setattr(desktop_app, "_SERVICE_ONNX", {})
    monkeypatch.setattr(
        desktop_app, "MODEL",
        desktop_app.load_onnx_model(default / "model.onnx", default / "model_onnx.json"),
    )
    return desktop_app.app.test_client()


def test_desktop_detect_default_service(desk_client) -> None:
    response = desk_client.post("/api/detect", json={"rows": _rows()})
    assert response.status_code == 200
    data = response.get_json()
    assert data["service"] == "default"
    assert data["model_service"] == "default"
    assert data["fallback"] is False
    assert len(data["points"]) == 32


def test_desktop_detect_unknown_service_falls_back(desk_client) -> None:
    response = desk_client.post(
        "/api/detect", json={"rows": _rows(), "service": "checkout"}
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["service"] == "checkout"
    assert data["model_service"] == "default"
    assert data["fallback"] is True


def test_desktop_detect_own_service_onnx(desk_client, tmp_path) -> None:
    models = tmp_path / "models"
    checkout = models / "checkout"
    checkout.mkdir(parents=True)
    shutil.copy2(models / "default" / "model.onnx", checkout / "model.onnx")
    shutil.copy2(models / "default" / "model_onnx.json", checkout / "model_onnx.json")
    response = desk_client.post(
        "/api/detect", json={"rows": _rows(), "service": "checkout"}
    )
    assert response.status_code == 200
    data = response.get_json()
    assert data["fallback"] is False
    assert data["model_service"] == "checkout"
    assert data["window"] == int(desktop_app.MODEL["window"])


def test_desktop_service_onnx_cached(desk_client, tmp_path, monkeypatch) -> None:
    models = tmp_path / "models"
    checkout = models / "checkout"
    checkout.mkdir(parents=True)
    shutil.copy2(models / "default" / "model.onnx", checkout / "model.onnx")
    shutil.copy2(models / "default" / "model_onnx.json", checkout / "model_onnx.json")
    assert desk_client.post(
        "/api/detect", json={"rows": _rows(), "service": "checkout"}
    ).status_code == 200

    def _no_reload(*args, **kwargs):
        raise AssertionError("ONNX-модель должна браться из кэша")

    monkeypatch.setattr(desktop_app, "load_onnx_model", _no_reload)
    assert desk_client.post(
        "/api/detect", json={"rows": _rows(), "service": "checkout"}
    ).status_code == 200
    assert "checkout" in desktop_app._SERVICE_ONNX


@pytest.mark.parametrize("bad", ["../etc", "history"])
def test_desktop_detect_invalid_service(desk_client, bad: str) -> None:
    response = desk_client.post("/api/detect", json={"rows": _rows(), "service": bad})
    assert response.status_code == 400


def test_desktop_detect_no_model_503(desk_client, monkeypatch) -> None:
    monkeypatch.setattr(desktop_app, "MODEL", {})
    response = desk_client.post("/api/detect", json={"rows": _rows()})
    assert response.status_code == 503


def test_desktop_detect_alert_carries_service(desk_client, tmp_path, monkeypatch) -> None:
    env = _alerts_env(monkeypatch, desktop_app, tmp_path)
    monkeypatch.setitem(desktop_app.STATE, "summary", {"threshold": 0.0})
    response = env["client"].post(
        "/api/detect", json={"rows": _rows(), "service": "payments"}
    )
    assert response.status_code == 200
    assert response.get_json()["alerts"]["sent"] == 1
    entries = env["log"].entries()
    assert len(entries) == 1
    assert entries[0]["service"] == "payments"
    assert entries[0]["alert"]["score"] is not None
