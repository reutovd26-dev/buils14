"""F-DSK-05: два режима «Полный» (PyTorch) / «Лёгкий» (ONNX only).

Автопереключение по наличию PyTorch, принудительный выбор через
TZ_DESKTOP_MODE, переключение через API и меню, бейдж режима в UI.
"""
from __future__ import annotations

import types

import pytest

import desktop_app
import desktop_window as dw
from test_desktop_window import _install_fake_webview, _menu_sections, _action


@pytest.fixture()
def mode_env(monkeypatch):
    monkeypatch.setattr(desktop_app, "APP_MODE", desktop_app.APP_MODE)
    monkeypatch.delenv("TZ_DESKTOP_MODE", raising=False)
    return desktop_app.app.test_client()


# ---------- автоопределение ----------


def test_detect_mode_full_with_torch(mode_env) -> None:
    assert desktop_app.detect_mode() == "full"


def test_detect_mode_light_without_torch(mode_env, monkeypatch) -> None:
    monkeypatch.setattr(desktop_app, "full_mode_available", lambda: False)
    assert desktop_app.detect_mode() == "light"


def test_detect_mode_env_forced_light(mode_env, monkeypatch) -> None:
    monkeypatch.setenv("TZ_DESKTOP_MODE", "light")
    assert desktop_app.detect_mode() == "light"


def test_detect_mode_env_full_without_torch_falls_back(mode_env, monkeypatch) -> None:
    monkeypatch.setenv("TZ_DESKTOP_MODE", "full")
    monkeypatch.setattr(desktop_app, "full_mode_available", lambda: False)
    assert desktop_app.detect_mode() == "light"  # автопереключение вниз


# ---------- API режима ----------


def test_health_reports_mode(mode_env) -> None:
    data = mode_env.get("/api/health").get_json()
    assert data["mode"] in ("full", "light")
    assert data["full_cycle"] == (data["mode"] == "full")


def test_mode_switch_light_and_back(mode_env) -> None:
    response = mode_env.post("/api/mode", json={"mode": "light"})
    assert response.status_code == 200
    assert response.get_json() == {"mode": "light", "full_cycle": False}
    health = mode_env.get("/api/health").get_json()
    assert health["mode"] == "light" and health["full_cycle"] is False
    # полный цикл в «Лёгком» режиме запрещён даже при наличии PyTorch
    assert mode_env.post("/api/fullcycle", json={}).status_code == 409
    response = mode_env.post("/api/mode", json={"mode": "full"})
    assert response.status_code == 200
    assert mode_env.get("/api/health").get_json()["full_cycle"] is True


def test_mode_validation(mode_env) -> None:
    assert mode_env.post("/api/mode", json={"mode": "turbo"}).status_code == 400
    assert mode_env.post("/api/mode", json={}).status_code == 400


def test_mode_full_without_torch_409(mode_env, monkeypatch) -> None:
    monkeypatch.setattr(desktop_app, "full_mode_available", lambda: False)
    response = mode_env.post("/api/mode", json={"mode": "full"})
    assert response.status_code == 409
    assert "PyTorch" in response.get_json()["error"]


# ---------- меню и UI ----------


def test_menu_mode_toggle(monkeypatch) -> None:
    monkeypatch.setattr(desktop_app, "APP_MODE", desktop_app.APP_MODE)
    fake, window = _install_fake_webview(monkeypatch)
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    action = _action(sections, "Настройки", "Режим: Полный ↔ Лёгкий")
    before = desktop_app.app.test_client().get("/api/health").get_json()["mode"]
    action.callback()
    after = desktop_app.app.test_client().get("/api/health").get_json()["mode"]
    assert before != after
    assert "location.reload()" in window.js
    # возвращаем режим обратно
    desktop_app.app.test_client().post("/api/mode", json={"mode": before})


def test_menu_mode_toggle_unavailable_shows_alert(monkeypatch) -> None:
    fake, window = _install_fake_webview(monkeypatch)
    monkeypatch.setattr(desktop_app, "APP_MODE", "light")
    monkeypatch.setattr(desktop_app, "full_mode_available", lambda: False)
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    _action(sections, "Настройки", "Режим: Полный ↔ Лёгкий").callback()
    assert any("alert(" in code for code in window.js)
    assert desktop_app.APP_MODE == "light"


def test_init_backend_logs_mode(monkeypatch, tmp_path) -> None:
    lines: list[str] = []
    monkeypatch.setattr(dw.backend, "log", lambda msg: lines.append(msg))
    monkeypatch.setattr(dw.backend, "setup_logging", lambda: None)
    monkeypatch.setattr(dw.backend, "APP_MODE", "light")
    args = types.SimpleNamespace(model=None, meta=None, data=None)
    dw.init_backend(args)
    assert any("Лёгкий" in line for line in lines)


def test_template_mode_badge() -> None:
    html = (dw.BASE_DIR / "web" / "templates" / "index.html").read_text(encoding="utf-8")
    assert 'id="modeBadge"' in html
    assert "режим: Полный (PyTorch)" in html
    assert "режим: Лёгкий (ONNX)" in html
