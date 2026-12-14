"""F-DSK-04: кнопка полного цикла с прогресс-баром и логами в реальном времени.

Сквозной тест выполняет настоящий цикл (генерация → обучение → ONNX →
обнаружение → отчёт → обновление дашборда) в изолированном tmp-каталоге
с минимальными параметрами (1 день, 2 эпохи), остальные проверки —
валидация параметров, конфликты, SSE-поток и видимость карточки.
"""
from __future__ import annotations

import time

import pytest

import desktop_app
import desktop_window as dw


@pytest.fixture()
def fc_env(tmp_path, monkeypatch):
    """Изоляция: данные/модели/отчёты в tmp, STATE и задача восстанавливаются."""
    monkeypatch.setattr(desktop_app, "BASE_DIR", tmp_path)
    monkeypatch.setattr(desktop_app, "DATA_DIR", tmp_path)
    monkeypatch.setattr(desktop_app, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(desktop_app, "FULLCYCLE_TASK", None)
    monkeypatch.setattr(desktop_app, "STATE", dict(desktop_app.STATE))
    monkeypatch.setattr(desktop_app, "MODEL", desktop_app.MODEL)
    (tmp_path / "models").mkdir()
    return {"tmp": tmp_path, "client": desktop_app.app.test_client()}


def _wait_done(timeout: float = 240.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        snapshot = desktop_app._fullcycle_snapshot()
        if snapshot["status"] in ("done", "error"):
            return snapshot
        time.sleep(0.25)
    raise AssertionError("полный цикл не завершился за отведённое время")


# ---------- запуск и сквозной цикл ----------


def test_fullcycle_end_to_end(fc_env) -> None:
    tmp, client = fc_env["tmp"], fc_env["client"]
    response = client.post(
        "/api/fullcycle",
        json={"days": 1, "epochs": 2, "arch": "mlp", "window": 30, "seed": 7},
    )
    assert response.status_code == 202
    assert response.get_json()["status"] == "running"

    task = _wait_done()
    assert task["status"] == "done", task.get("error")
    assert task["progress"] == 1.0
    assert task["result"]["points"] == 1440
    # лог содержит все шаги цикла
    log = "\n".join(task["log"])
    for step in ("generate", "train", "export", "detect", "evaluate", "apply"):
        assert f"[{step}]" in log
    assert "Эпоха 2/2" in log  # прогресс обучения по эпохам

    # артефакты цикла на диске
    assert (tmp / "data" / "telemetry.csv").exists()
    assert (tmp / "models" / "model.pt").exists()
    assert (tmp / "models" / "model.onnx").exists()
    assert (tmp / "models" / "model_onnx.json").exists()
    assert (tmp / "reports" / "detections.csv").exists()
    assert (tmp / "reports" / "report.md").exists()
    # fallback-модель обновлена (F-MSV-02), дашборд загружен новыми данными
    assert (tmp / "models" / "default" / "model.onnx").exists()
    assert desktop_app.STATE["df"] is not None
    assert len(desktop_app.STATE["df"]) == 1440
    assert desktop_app.MODEL  # ONNX-модель перезагружена
    assert task["result"]["onnx_max_diff"] < 1e-3


def test_fullcycle_error_goes_to_task(fc_env, monkeypatch) -> None:
    client = fc_env["client"]

    def boom(**kwargs):
        raise RuntimeError("генератор сломан")

    monkeypatch.setattr(desktop_app, "generate_telemetry", boom)
    response = client.post("/api/fullcycle", json={"days": 1, "epochs": 1})
    assert response.status_code == 202
    task = _wait_done(timeout=30)
    assert task["status"] == "error"
    assert "генератор сломан" in task["error"]
    assert any("[error]" in line for line in task["log"])


# ---------- валидация и конфликты ----------


def test_fullcycle_requires_torch(fc_env, monkeypatch) -> None:
    monkeypatch.setattr(desktop_app, "full_mode_available", lambda: False)
    response = fc_env["client"].post("/api/fullcycle", json={})
    assert response.status_code == 409
    assert "Полный" in response.get_json()["error"]


def test_fullcycle_param_validation(fc_env) -> None:
    client = fc_env["client"]
    for body in (
        {"days": 0},
        {"days": 61},
        {"epochs": "много"},
        {"arch": "cnn"},
        {"service": "../etc"},
        {"start": "не дата"},
        {"window": 2},
    ):
        response = client.post("/api/fullcycle", json=body)
        assert response.status_code == 400, body
        assert "error" in response.get_json()


def test_fullcycle_conflict_while_running(fc_env, monkeypatch) -> None:
    monkeypatch.setattr(
        desktop_app,
        "FULLCYCLE_TASK",
        {"status": "running", "log": [], "progress": 0.5},
    )
    response = fc_env["client"].post("/api/fullcycle", json={})
    assert response.status_code == 409
    assert "уже выполняется" in response.get_json()["error"]


def test_fullcycle_status_idle(fc_env) -> None:
    data = fc_env["client"].get("/api/fullcycle/status").get_json()
    assert data["status"] == "idle"
    assert data["progress"] == 0.0


def test_fullcycle_stream_idle_404(fc_env) -> None:
    assert fc_env["client"].get("/api/fullcycle/stream").status_code == 404


def test_fullcycle_stream_sse(fc_env) -> None:
    client = fc_env["client"]
    assert client.post(
        "/api/fullcycle", json={"days": 1, "epochs": 1, "seed": 3}
    ).status_code == 202
    _wait_done()
    response = client.get("/api/fullcycle/stream")
    assert response.mimetype == "text/event-stream"
    body = response.get_data(as_text=True)
    assert '"status": "done"' in body
    assert "event: end" in body


# ---------- режим «Полный» и UI ----------


def test_health_full_cycle_flag(fc_env, monkeypatch) -> None:
    client = fc_env["client"]
    assert client.get("/api/health").get_json()["full_cycle"] is True
    monkeypatch.setattr(desktop_app.importlib.util, "find_spec", lambda name: None)
    assert client.get("/api/health").get_json()["full_cycle"] is False


def test_template_fullcycle_card_and_js() -> None:
    html = (dw.BASE_DIR / "web" / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="fullcycleCard" style="display:none"' in html
    assert 'id="fullcycleBtn"' in html
    assert 'id="fullcycleProgress"' in html
    assert 'id="fullcycleLog"' in html
    assert "/api/fullcycle/stream" in html
    assert "loadFullcycleCapability()" in html


def test_view_menu_has_fullcycle_item(monkeypatch) -> None:
    from test_desktop_window import _install_fake_webview, _menu_sections, _action

    fake, window = _install_fake_webview(monkeypatch)
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    _action(sections, "Вид", "Полный цикл…").callback()
    assert 'focusCard("fullcycleCard")' in window.js
