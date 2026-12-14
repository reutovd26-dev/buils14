"""F-RET-07: живой поток переобучения (SSE), история версий, авто-режим."""
from __future__ import annotations

import json
import time

import pandas as pd

from web import app as webapp


def _prepare(monkeypatch, runner) -> None:
    webapp.STATE.clear()
    webapp.STATE["df"] = pd.DataFrame(
        {"timestamp": pd.date_range("2026-01-01", periods=10, freq="1min")}
    )
    monkeypatch.setattr(webapp, "run_retrain", runner)


def test_retrain_stream_yields_snapshots(monkeypatch) -> None:
    def fake_run(cfg, df, settings=None, progress=None) -> dict:
        progress(
            "train", 0.4, "Эпоха 1",
            {"loss_history": [{"epoch": 1, "train_loss": 1.0, "val_loss": 1.2}]},
        )
        return {"replaced": False, "f1_old": 0.2, "f1_new": 0.21}

    _prepare(monkeypatch, fake_run)
    client = webapp.app.test_client()
    task_id = client.post("/api/retrain", json={"days": 7}).get_json()["task_id"]

    response = client.get(f"/api/retrain/{task_id}/stream")
    assert response.status_code == 200
    assert response.mimetype == "text/event-stream"

    payloads = []
    for chunk in response.response:
        text = chunk.decode("utf-8") if isinstance(chunk, bytes) else chunk
        for block in text.split("\n\n"):
            if block.startswith("data: "):
                data = block[len("data: "):].strip()
                if data:
                    payloads.append(json.loads(data))
        if payloads and payloads[-1].get("status") in ("done", "error"):
            break
    assert payloads, "поток не отдал ни одного события"
    assert payloads[-1]["status"] == "done"
    assert payloads[-1]["loss_history"][0]["epoch"] == 1


def test_retrain_stream_unknown_task() -> None:
    client = webapp.app.test_client()
    assert client.get("/api/retrain/nope/stream").status_code == 404


def test_retrain_history_endpoint(tmp_path, monkeypatch) -> None:
    model_dir = tmp_path / "models"
    (model_dir / "history").mkdir(parents=True)
    (model_dir / "history" / "model_20260101_000000_meta.json").write_text(
        json.dumps(
            {
                "created_at": "2026-01-01T00:00:00",
                "f1_old": 0.5,
                "f1_new": 0.6,
                "f1_gain": 0.1,
                "replaced": True,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(webapp, "MODEL_PATH", model_dir / "model.pt")
    client = webapp.app.test_client()
    data = client.get("/api/retrain/history").get_json()
    assert data["total"] == 1
    assert data["history"][0]["f1_new"] == 0.6


def test_auto_retrain_toggle(monkeypatch) -> None:
    client = webapp.app.test_client()
    initial = client.get("/api/retrain/auto").get_json()
    assert "enabled" in initial

    enabled = client.post("/api/retrain/auto", json={"enabled": True, "days": 5}).get_json()
    assert enabled["enabled"] is True
    assert enabled["days"] == 5

    assert client.post("/api/retrain/auto", json={"days": 0}).status_code == 400

    disabled = client.post("/api/retrain/auto", json={"enabled": False}).get_json()
    assert disabled["enabled"] is False


def test_maybe_auto_retrain_requires_severity(monkeypatch) -> None:
    started: list = []
    monkeypatch.setattr(
        webapp, "_create_retrain_task",
        lambda *a, **k: started.append((a, k)) or {"task_id": "t", "status": "queued"},
    )
    webapp.AUTO_RETRAIN_STATE["enabled"] = True
    try:
        assert webapp._maybe_auto_retrain({"drift_detected": False, "severity": "high"}) is None
        assert webapp._maybe_auto_retrain({"drift_detected": True, "severity": "low"}) is None
        result = webapp._maybe_auto_retrain({"drift_detected": True, "severity": "high"})
        assert result and result["trigger"] == "drift"
        assert started
        # cooldown не даёт запустить вторую задачу сразу
        assert webapp._maybe_auto_retrain({"drift_detected": True, "severity": "high"}) is None
    finally:
        webapp.AUTO_RETRAIN_STATE["enabled"] = False
        webapp.LAST_AUTO_RETRAIN = 0.0
        time.sleep(0)
