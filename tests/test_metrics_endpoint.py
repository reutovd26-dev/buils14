"""NF-05: /metrics в формате Prometheus.

Проверяем контракт экспозиции (HELP/TYPE, имена и типы метрик), обновление
gauge'ей и гистограммы при инференсе, счётчики алертов и HTTP-трафика,
экранирование меток и наличие эндпоинта и в веб-, и в десктоп-приложении.
"""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd
import pytest

import desktop_app
from src.detect import load_model_bundle
from src.observability import METRICS, MetricsRegistry, observe_inference, record_delivery
from web import app as webapp

ROOT_MODELS = webapp.MODELS_DIR


@pytest.fixture(autouse=True)
def _clean_metrics():
    METRICS.reset()
    yield
    METRICS.reset()


def _rows(n: int = 32) -> list[dict]:
    base = {
        "cpu_percent": 50.0, "memory_mb": 760.0, "latency_p95_ms": 64.0,
        "request_rate_rps": 112.0, "error_rate_pct": 0.4, "queue_size": 16.0,
        "disk_io_mbs": 10.0, "gc_pause_ms": 7.8,
        "thread_pool_busy_pct": 43.0, "network_kb_s": 194.0,
    }
    stamps = pd.date_range("2026-12-14 12:00", periods=n, freq="1min")
    return [{"timestamp": stamp.isoformat(), **base} for stamp in stamps]


@pytest.fixture()
def web_model(monkeypatch):
    bundle = load_model_bundle(ROOT_MODELS / "default" / "model.pt")
    monkeypatch.setattr(webapp, "_MODEL_BUNDLE", bundle)
    monkeypatch.setattr(webapp, "_SERVICE_MODELS", {})
    return bundle


# ---------- контракт экспозиции ----------


def test_metrics_endpoint_returns_prometheus_text() -> None:
    client = webapp.app.test_client()
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["Content-Type"].startswith("text/plain")
    body = response.get_data(as_text=True)
    assert "# HELP" in body and "# TYPE" in body


def test_metrics_after_inference(web_model) -> None:
    client = webapp.app.test_client()
    response = client.post("/api/detect", json={"rows": _rows()})
    assert response.status_code == 200, response.get_json()
    body = client.get("/metrics").get_data(as_text=True)
    assert 'anomaly_score{service="default"}' in body
    assert 'reconstruction_error{service="default"}' in body
    assert 'inference_latency_seconds_count{service="default"}' in body
    assert "# TYPE inference_latency_seconds histogram" in body
    assert 'http_requests_total{endpoint="/api/detect",method="POST",status="200"}' in body


def test_metrics_available_in_desktop_app() -> None:
    client = desktop_app.app.test_client()
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "text/plain" in response.headers["Content-Type"]


# ---------- обновление значений ----------


def test_observe_inference_sets_gauges_and_histogram() -> None:
    observe_inference(0.012, 0.42, "checkout")
    body = METRICS.render()
    assert 'anomaly_score{service="checkout"} 0.42' in body
    assert 'reconstruction_error{service="checkout"} 0.42' in body
    assert 'inference_latency_seconds_count{service="checkout"} 1' in body
    # 0.012 попадает в bucket le=0.025, но не в le=0.01
    assert 'inference_latency_seconds_bucket{service="checkout",le="0.01"} 0' in body
    assert 'inference_latency_seconds_bucket{service="checkout",le="0.025"} 1' in body
    assert 'inference_latency_seconds_bucket{service="checkout",le="+Inf"} 1' in body


def test_observe_inference_ignores_nan_score() -> None:
    observe_inference(0.001, float("nan"), "default")
    body = METRICS.render()
    assert "anomaly_score" not in body
    assert 'inference_latency_seconds_count{service="default"} 1' in body


def test_record_delivery_sent_and_failed() -> None:
    delivery = SimpleNamespace(
        suppressed=False,
        reason="",
        results=[
            SimpleNamespace(channel="telegram", ok=True),
            SimpleNamespace(channel="webhook", ok=False),
        ],
    )
    record_delivery(delivery)
    body = METRICS.render()
    assert 'alerts_sent_total{channel="telegram",status="sent"} 1' in body
    assert 'alerts_sent_total{channel="webhook",status="failed"} 1' in body
    assert "# TYPE alerts_sent_total counter" in body


def test_record_delivery_suppressed_and_unroutable() -> None:
    record_delivery(SimpleNamespace(suppressed=True, reason="cooldown", results=[]))
    record_delivery(SimpleNamespace(suppressed=False, reason="нет маршрута", results=[]))
    body = METRICS.render()
    assert 'alerts_suppressed_total{reason="cooldown"} 1' in body
    assert 'alerts_suppressed_total{reason="нет маршрута"} 1' in body


# ---------- формат и устойчивость ----------


def test_label_escaping() -> None:
    registry = MetricsRegistry()
    registry.increment("custom_total", {"name": 'a"b\\c\nd'})
    text = registry.render()
    assert 'custom_total{name="a\\"b\\\\c\\nd"} 1' in text


def test_empty_registry_renders_empty_string() -> None:
    assert MetricsRegistry().render() == ""


def test_histogram_large_value_goes_to_inf_only() -> None:
    registry = MetricsRegistry()
    registry.observe("latency_seconds", 120.0, {"x": "y"})
    text = registry.render()
    finite = [line for line in text.splitlines() if "_bucket{" in line and "+Inf" not in line]
    assert all(line.endswith(" 0") for line in finite)
    assert 'latency_seconds_bucket{x="y",le="+Inf"} 1' in text


def test_metrics_registry_thread_safe_increment() -> None:
    import threading

    registry = MetricsRegistry()

    def worker() -> None:
        for _ in range(200):
            registry.increment("events_total")

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert "events_total 800" in registry.render()
