"""API настольного приложения: загрузка CSV, порог, экспорт, режим без разметки."""
from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest

import desktop_app
from config import Config
from export_onnx import export_onnx
from src.detect import load_model_bundle
from src.generator import generate_telemetry
from src.train import train


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("desktop")
    df = generate_telemetry(days=1, start="2026-03-01", seed=11)
    cfg = Config()
    cfg.window = 10
    cfg.epochs = 2
    cfg.model_dir = tmp
    cfg.report_dir = tmp / "reports"
    cfg.data_dir = tmp / "data"
    cfg.ensure_dirs()
    train(cfg, df, model_path=tmp / "model.pt", verbose=False)
    bundle = load_model_bundle(tmp / "model.pt")
    export_onnx(bundle, tmp / "model.onnx", tmp / "model_onnx.json")
    desktop_app.MODEL = desktop_app.load_onnx_model(
        tmp / "model.onnx", tmp / "model_onnx.json"
    )
    desktop_app.STATE.clear()
    df.to_csv(tmp / "telemetry.csv", index=False)
    unlabeled = df.drop(columns=["is_anomaly", "anomaly_type", "anomaly_id"])
    unlabeled.to_csv(tmp / "unlabeled.csv", index=False)
    with desktop_app.app.test_client() as test_client:
        yield test_client, tmp


def _upload(client, path: Path, name: str = "data.csv"):
    return client.post(
        "/api/load",
        data={"file": (io.BytesIO(path.read_bytes()), name)},
        content_type="multipart/form-data",
    )


def test_health_and_index(client) -> None:
    app_client, _ = client
    response = app_client.get("/api/health")
    assert response.status_code == 200
    assert response.get_json()["model_available"] is True
    assert app_client.get("/").status_code == 200


def test_upload_scores_and_metrics(client) -> None:
    app_client, tmp = client
    response = _upload(app_client, tmp / "telemetry.csv", "telemetry.csv")
    assert response.status_code == 200
    body = response.get_json()
    assert body["points"] == 1440
    assert body["labeled"] is True
    assert body["threshold"] > 0

    summary = app_client.get("/api/summary").get_json()
    assert summary["labeled"] is True
    assert "f1" in summary and "precision" in summary
    assert summary["source"] == "telemetry.csv"

    series = app_client.get("/api/series?metric=cpu_percent").get_json()
    assert len(series["points"]) > 0
    point = series["points"][-1]
    assert {"t", "v", "s", "p", "y"} <= set(point)

    events = app_client.get("/api/anomalies").get_json()
    assert "events" in events and "total" in events


def test_threshold_and_export(client) -> None:
    app_client, tmp = client
    assert _upload(app_client, tmp / "telemetry.csv").status_code == 200
    response = app_client.post("/api/threshold", json={"value": 0.0})
    assert response.status_code == 200
    assert response.get_json()["predicted_anomalies"] > 0
    summary = app_client.get("/api/summary").get_json()
    assert summary["threshold"] == 0.0
    assert summary["threshold_method"] == "manual"

    response = app_client.get("/api/export")
    assert response.status_code == 200
    assert "text/csv" in response.content_type
    frame = pd.read_csv(io.BytesIO(response.data))
    assert {"timestamp", "score", "is_anomaly_pred", "top_features"} <= set(frame.columns)

    assert app_client.post("/api/threshold", json={"value": "abc"}).status_code == 400
    assert app_client.post("/api/threshold", json={"value": -1}).status_code == 400


def test_upload_without_labels(client) -> None:
    app_client, tmp = client
    response = _upload(app_client, tmp / "unlabeled.csv", "pcguard.csv")
    assert response.status_code == 200
    body = response.get_json()
    assert body["labeled"] is False
    summary = app_client.get("/api/summary").get_json()
    assert summary["labeled"] is False
    assert summary["threshold_method"] == "quantile"
    assert "f1" not in summary
    assert summary["episodes"] >= 0


def test_upload_validation(client) -> None:
    app_client, tmp = client
    response = app_client.post(
        "/api/load",
        data={"file": (io.BytesIO(b"a,b\n1,2\n"), "bad.csv")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    short = pd.read_csv(tmp / "telemetry.csv").head(3)
    response = app_client.post(
        "/api/load",
        data={"file": (io.BytesIO(short.to_csv(index=False).encode()), "short.csv")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert "мало строк" in response.get_json()["error"]
