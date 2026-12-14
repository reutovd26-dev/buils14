"""F-INT-03: /api/explain + модальное окно объяснения в дашборде.

Web (PyTorch) и desktop (ONNX): heatmap вкладов, counterfactual,
оригинал vs реконструкция; фильтр по сервису и роутинг модели (F-MSV-03/04).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

import desktop_app
from src.data import ALL_FEATURES, FEATURES, add_time_features
from src.generator import generate_telemetry
from web import app as webapp

ROOT = Path(__file__).resolve().parent.parent


def _data() -> pd.DataFrame:
    df = generate_telemetry(days=1, start="2026-03-01", seed=11)
    return add_time_features(df)


@pytest.fixture(params=["web", "desktop"])
def env(request, monkeypatch):
    module = webapp if request.param == "web" else desktop_app
    df = _data()
    monkeypatch.setitem(module.STATE, "df", df)
    monkeypatch.setitem(module.STATE, "summary", {"window": 30, "threshold": 0.5})
    monkeypatch.setitem(module.STATE, "labeled", True)
    monkeypatch.setitem(module.STATE, "source", "telemetry.csv")
    if request.param == "web":
        monkeypatch.setattr(webapp, "_MODEL_BUNDLE", None)
        monkeypatch.setattr(webapp, "_SERVICE_MODELS", {})
    else:
        monkeypatch.setattr(desktop_app, "_SERVICE_ONNX", {})
        monkeypatch.setattr(
            desktop_app,
            "MODEL",
            desktop_app.load_onnx_model(
                desktop_app.MODELS_DIR / "default" / "model.onnx",
                desktop_app.MODELS_DIR / "default" / "model_onnx.json",
            ),
        )
    return module, module.app.test_client(), df


def _check_explanation(data: dict, window: int) -> None:
    assert len(data["contribution"]) == window
    assert all(len(row) == len(FEATURES) for row in data["contribution"])
    assert data["features"] == list(FEATURES)
    assert len(data["timestamps"]) == window
    for name in ALL_FEATURES:
        assert len(data["original"][name]) == window
        assert len(data["reconstruction"][name]) == window
    cf = data["counterfactual"]
    assert len(cf["single"]) == len(FEATURES)
    assert cf["error_before"] > 0
    assert set(cf["best_features"]) <= set(FEATURES)
    assert len(data["top_features"]) == 3
    assert data["score"] == pytest.approx(data["error_before"])


# ---------- базовое объяснение ----------


def test_explain_default(env) -> None:
    module, client, df = env
    t = df["timestamp"].iloc[100].isoformat()
    response = client.get(f"/api/explain?t={t}")
    assert response.status_code == 200
    data = response.get_json()
    window = int(module.MODEL["window"]) if module is desktop_app else 30
    _check_explanation(data, window)
    assert data["fallback"] is False
    assert data["model_service"] == "default"
    assert pd.Timestamp(data["end"]) == pd.Timestamp(t)


def test_explain_early_point_400(env) -> None:
    _, client, df = env
    t = df["timestamp"].iloc[5].isoformat()
    assert client.get(f"/api/explain?t={t}").status_code == 400


def test_explain_bad_params(env) -> None:
    _, client, df = env
    assert client.get("/api/explain").status_code == 400
    assert client.get("/api/explain?t=not-a-date").status_code == 400
    assert client.get("/api/explain?t=2030-01-01T00:00:00").status_code == 404


def test_explain_top_k(env) -> None:
    _, client, df = env
    t = df["timestamp"].iloc[100].isoformat()
    one = client.get(f"/api/explain?t={t}&top_k=1").get_json()
    assert len(one["top_features"]) == 1
    assert len(one["counterfactual"]["cumulative"]) <= 1
    big = client.get(f"/api/explain?t={t}&top_k=999").get_json()
    assert len(big["top_features"]) == len(FEATURES)


# ---------- сервис: фильтр + роутинг модели ----------


def test_explain_service_fallback(env) -> None:
    _, client, df = env
    t = df["timestamp"].iloc[100].isoformat()
    data = client.get(f"/api/explain?t={t}&service=orders-service").get_json()
    assert data["service"] == "orders-service"
    assert data["fallback"] is True
    assert data["model_service"] == "default"
    assert len(data["contribution"]) == 30


def test_explain_service_filter_shifts_window(env, monkeypatch) -> None:
    module, client, df = env
    df = df.copy()
    df.loc[df.index >= 720, "service"] = "checkout"
    monkeypatch.setitem(module.STATE, "df", df)
    t = df["timestamp"].iloc[800].isoformat()  # 81-я точка checkout
    data = client.get(f"/api/explain?t={t}&service=checkout").get_json()
    assert data["service"] == "checkout"
    assert pd.Timestamp(data["end"]) == pd.Timestamp(t)
    # окно построено по строкам checkout, а не всего df
    assert pd.Timestamp(data["start"]) == df["timestamp"].iloc[800 - 29]


def test_explain_invalid_service_400(env) -> None:
    _, client, df = env
    t = df["timestamp"].iloc[100].isoformat()
    assert client.get(f"/api/explain?t={t}&service=../etc").status_code == 400


def test_explain_no_data_400(monkeypatch) -> None:
    for module in (webapp, desktop_app):
        monkeypatch.setitem(module.STATE, "df", None)
        assert module.app.test_client().get("/api/explain?t=2026-03-01T01:40:00").status_code == 400


# ---------- max_score_t в событиях ----------


def _episodes_frame() -> pd.DataFrame:
    rows = []
    for i in range(40):
        hot = i >= 30
        rows.append(
            {
                "timestamp": pd.Timestamp("2026-12-14 12:00") + pd.Timedelta(minutes=i),
                "service": "checkout",
                **{name: 50.0 for name in FEATURES},
                "score": 0.9 if hot else 0.1,
                "is_anomaly": int(hot),
                "is_anomaly_pred": int(hot),
                "anomaly_type": "cpu_spike" if hot else "",
                "top_features": "cpu_percent" if hot else "",
            }
        )
    return pd.DataFrame(rows)


def test_anomalies_carry_max_score_t(monkeypatch) -> None:
    for module in (webapp, desktop_app):
        monkeypatch.setitem(module.STATE, "df", _episodes_frame())
        monkeypatch.setitem(module.STATE, "labeled", True)
        data = module.app.test_client().get("/api/anomalies").get_json()
        assert data["total"] == 1
        event = data["events"][0]
        assert "max_score_t" in event
        stamp = pd.Timestamp(event["max_score_t"])
        assert pd.Timestamp(event["start"]) <= stamp <= pd.Timestamp(event["end"])


# ---------- фронтенд ----------


def test_template_has_explain_modal() -> None:
    html = (ROOT / "web" / "templates" / "index.html").read_text(encoding="utf-8")
    for fragment in (
        'id="explainOverlay"',
        'id="explainHeatmap"',
        'id="explainCf"',
        'id="explainCompare"',
        'id="explainFeature"',
        "async function openExplain(t)",
        "withService('/api/explain?t=' + encodeURIComponent(t))",
        "function drawExplainHeatmap(data)",
        "function renderCounterfactual(data)",
        "function drawExplainCompare()",
        "explain: true",
        "Объяснить",
        "event.max_score_t || event.end",
        "if (e.key === 'Escape') closeExplain();",
    ):
        assert fragment in html, fragment
