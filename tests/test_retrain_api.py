"""Тесты REST API асинхронного переобучения (F-RET-06)."""
from __future__ import annotations

import time

import pandas as pd

from web import app as webapp


def _prepare(monkeypatch, runner) -> None:
    webapp.STATE.clear()
    webapp.STATE["df"] = pd.DataFrame(
        {"timestamp": pd.date_range("2026-01-01", periods=10, freq="1min")}
    )
    monkeypatch.setattr(webapp, "run_retrain", runner)


def test_retrain_api_async_flow(monkeypatch) -> None:
    def fake_run_retrain(cfg, df, settings=None, progress=None) -> dict:
        assert settings.days == 7
        progress(
            "train",
            0.5,
            "Эпоха 1",
            {"loss_history": [{"epoch": 1, "train_loss": 1.0, "val_loss": 2.0}]},
        )
        return {"replaced": True, "f1_old": 0.1, "f1_new": 0.2, "message": "готово"}

    _prepare(monkeypatch, fake_run_retrain)
    client = webapp.app.test_client()

    response = client.post("/api/retrain", json={"days": 7})
    assert response.status_code == 202
    task_id = response.get_json()["task_id"]
    assert task_id

    task = {}
    for _ in range(200):
        task = client.get(f"/api/retrain/{task_id}").get_json()
        if task["status"] in ("done", "error"):
            break
        time.sleep(0.02)

    assert task["status"] == "done"
    assert task["progress"] == 1.0
    assert task["result"]["replaced"] is True
    assert task["loss_history"][0]["epoch"] == 1
    assert any("Эпоха 1" in line for line in task["log"])


def test_retrain_api_validation(monkeypatch) -> None:
    _prepare(monkeypatch, lambda *a, **k: {})
    client = webapp.app.test_client()

    assert client.post("/api/retrain", json={"days": 0}).status_code == 400
    assert client.post("/api/retrain", json={"days": 400}).status_code == 400
    assert (
        client.post("/api/retrain", json={"days": 7, "holdout_frac": 0.9}).status_code
        == 400
    )
    assert (
        client.post(
            "/api/retrain", json={"days": 7, "min_f1_improvement": -1}
        ).status_code
        == 400
    )


def test_retrain_api_requires_data(monkeypatch) -> None:
    _prepare(monkeypatch, lambda *a, **k: {})
    webapp.STATE.clear()
    client = webapp.app.test_client()
    response = client.post("/api/retrain", json={"days": 7})
    assert response.status_code == 400
    assert "не загружены" in response.get_json()["error"]


def test_retrain_api_unknown_task() -> None:
    client = webapp.app.test_client()
    response = client.get("/api/retrain/does-not-exist")
    assert response.status_code == 404
