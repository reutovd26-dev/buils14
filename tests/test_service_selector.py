"""F-MSV-04: глобальный селектор сервиса — фильтрация всех графиков/KPI.

Бэкенд web и desktop: /api/services, параметр service у summary/series/
anomalies/sample/export (и drift в web), пустой результат, ключ all.
Фронтенд: селектор в тулбаре, withService во всех запросах данных.
"""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

import desktop_app
from src.data import FEATURES
from web import app as webapp

ROOT = Path(__file__).resolve().parent.parent


def _frame() -> pd.DataFrame:
    """Два сервиса по 40 точек; аномальный эпизод только у checkout (i >= 30)."""
    rows = []
    for service, base in (("checkout", 50.0), ("payments", 55.0)):
        for i in range(40):
            hot = service == "checkout" and i >= 30
            rows.append(
                {
                    "timestamp": pd.Timestamp("2026-12-14 12:00")
                    + pd.Timedelta(minutes=i),
                    "service": service,
                    **{name: base for name in FEATURES},
                    "score": 0.9 if hot else 0.1,
                    "is_anomaly": int(hot),
                    "is_anomaly_pred": int(hot),
                    "threshold": 0.5,
                    "anomaly_type": "cpu_spike" if hot else "",
                    "anomaly_id": 1 if hot else -1,
                    "top_features": "cpu_percent" if hot else "",
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(params=["web", "desktop"])
def env(request, monkeypatch):
    module = webapp if request.param == "web" else desktop_app
    monkeypatch.setitem(module.STATE, "df", _frame())
    monkeypatch.setitem(
        module.STATE,
        "summary",
        {"threshold": 0.5, "threshold_method": "manual", "window": 30, "model_arch": "lstm"},
    )
    monkeypatch.setitem(module.STATE, "labeled", True)
    monkeypatch.setitem(module.STATE, "source", "multi.csv")
    return module, module.app.test_client()


# ---------- /api/services ----------


def test_services_list(env) -> None:
    module, client = env
    data = client.get("/api/services").get_json()
    assert data["loaded"] is True
    by_name = {item["name"]: item for item in data["services"]}
    assert set(by_name) == {"checkout", "payments"}
    assert by_name["checkout"]["points"] == 40
    assert by_name["checkout"]["predicted_anomalies"] == 10
    assert by_name["payments"]["predicted_anomalies"] == 0
    assert "default" in data["registry"]


def test_services_no_data(monkeypatch) -> None:
    for module in (webapp, desktop_app):
        monkeypatch.setitem(module.STATE, "df", None)
        data = module.app.test_client().get("/api/services").get_json()
        assert data["loaded"] is False
        assert data["services"] == []
        assert "default" in data["registry"]


# ---------- summary / KPI ----------


def test_summary_all_services(env) -> None:
    _, client = env
    data = client.get("/api/summary").get_json()
    assert data["points"] == 80
    assert data["service_filter"] is None
    assert isinstance(data["period"], list)


def test_summary_filtered(env) -> None:
    _, client = env
    checkout = client.get("/api/summary?service=checkout").get_json()
    assert checkout["points"] == 40
    assert checkout["service"] == "checkout"
    assert checkout["service_filter"] == "checkout"
    assert checkout["predicted_anomalies"] == 10
    payments = client.get("/api/summary?service=payments").get_json()
    assert payments["points"] == 40
    assert payments["predicted_anomalies"] == 0


def test_summary_unknown_service_empty(env) -> None:
    _, client = env
    response = client.get("/api/summary?service=ghost")
    assert response.status_code == 200
    data = response.get_json()
    assert data["points"] == 0
    assert data["period"] is None
    assert data["service"] == "ghost"


def test_summary_all_keyword(env) -> None:
    _, client = env
    assert client.get("/api/summary?service=all").get_json()["points"] == 80
    assert client.get("/api/summary?service=").get_json()["points"] == 80


# ---------- series / графики ----------


def test_series_filtered(env) -> None:
    _, client = env
    data = client.get("/api/series?metric=cpu_percent&service=payments").get_json()
    assert data["service"] == "payments"
    assert len(data["points"]) == 40
    assert all(point["v"] == 55.0 for point in data["points"])
    assert all(point["p"] == 0 for point in data["points"])
    checkout = client.get("/api/series?metric=cpu_percent&service=checkout").get_json()
    assert len(checkout["points"]) == 40
    assert sum(point["p"] for point in checkout["points"]) == 10


def test_series_all_and_unknown(env) -> None:
    _, client = env
    assert len(client.get("/api/series").get_json()["points"]) == 80
    ghost = client.get("/api/series?service=ghost").get_json()
    assert ghost["loaded"] is True
    assert ghost["points"] == []


def test_series_filtered_range(env) -> None:
    _, client = env
    data = client.get("/api/series?service=checkout&range=24h").get_json()
    assert len(data["points"]) == 40  # весь ряд checkout внутри 24 часов


# ---------- anomalies / таблица событий ----------


def test_anomalies_filtered(env) -> None:
    _, client = env
    checkout = client.get("/api/anomalies?service=checkout").get_json()
    assert checkout["service"] == "checkout"
    assert checkout["total"] == 1
    assert checkout["events"][0]["points"] == 10
    assert checkout["events"][0]["true_type"] == "cpu_spike"
    payments = client.get("/api/anomalies?service=payments").get_json()
    assert payments["total"] == 0
    assert client.get("/api/anomalies").get_json()["total"] == 1


def test_anomalies_unknown_service(env) -> None:
    _, client = env
    data = client.get("/api/anomalies?service=ghost").get_json()
    assert data["loaded"] is True
    assert data["total"] == 0
    assert data["events"] == []


# ---------- sample / онлайн-проверка ----------


def test_sample_filtered(env) -> None:
    _, client = env
    data = client.get("/api/sample?service=payments&n=30").get_json()
    assert data["service"] == "payments"
    assert len(data["rows"]) == 30
    assert all(row["cpu_percent"] == 55.0 for row in data["rows"])


def test_sample_unknown_service_400(env) -> None:
    _, client = env
    response = client.get("/api/sample?service=ghost")
    assert response.status_code == 400
    assert "ghost" in response.get_json()["error"]


# ---------- export ----------


def test_export_filtered(env) -> None:
    _, client = env
    response = client.get("/api/export?service=checkout")
    assert response.status_code == 200
    out = pd.read_csv(io.StringIO(response.data.decode("utf-8")))
    assert len(out) == 40
    assert set(out["service"]) == {"checkout"}
    full = pd.read_csv(io.StringIO(client.get("/api/export").data.decode("utf-8")))
    assert len(full) == 80


# ---------- drift (только web) ----------


def test_drift_filtered_ignores_stored(monkeypatch) -> None:
    monkeypatch.setitem(webapp.STATE, "df", _frame())
    monkeypatch.setitem(
        webapp.STATE,
        "summary",
        {"window": 30, "drift": {"severity": "high", "marker": "stored"}},
    )
    client = webapp.app.test_client()
    unfiltered = client.get("/api/drift").get_json()
    assert unfiltered.get("marker") == "stored"
    filtered = client.get("/api/drift?service=checkout").get_json()
    assert filtered.get("marker") is None
    assert filtered["service"] == "checkout"
    assert "auto_retrain" not in filtered


def test_drift_unknown_service_400(monkeypatch) -> None:
    monkeypatch.setitem(webapp.STATE, "df", _frame())
    response = webapp.app.test_client().get("/api/drift?service=ghost")
    assert response.status_code == 400


# ---------- фронтенд ----------


def test_template_has_service_selector() -> None:
    html = (ROOT / "web" / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="serviceSelect"' in html
    assert "Все сервисы" in html
    assert "function withService(url)" in html
    assert "fetch('/api/services')" in html
    # все запросы данных идут через withService
    for fragment in (
        "withService(API.summary)",
        "withService(API.series(state.metric, state.range))",
        "withService(API.anomalies)",
        "withService('/api/drift')",
        "withService('/api/export')",
    ):
        assert fragment in html, fragment
    assert "state.service = e.target.value" in html
