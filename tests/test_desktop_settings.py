"""F-DSK-07: сохранение настроек в профиле пользователя (%APPDATA% / ~/.config).

Пути по платформам, значения по умолчанию, атомарная запись, устойчивость
к повреждённому файлу и read-only окружению; интеграция с desktop_window:
режим, последний CSV, размер окна, сворачивание в трей.
"""
from __future__ import annotations

import json
import types

import pytest

import desktop_window as dw
from src import desktop_settings as ds
from test_desktop_window import _install_fake_webview, _menu_sections, _action, _csv


@pytest.fixture(autouse=True)
def settings_tmp(tmp_path, monkeypatch):
    path = tmp_path / "profile" / "settings.json"
    monkeypatch.setenv("TZ_SETTINGS_PATH", str(path))
    return path


# ---------- пути по платформам ----------


def test_settings_path_windows(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("TZ_SETTINGS_PATH", raising=False)
    monkeypatch.setattr(ds.sys, "platform", "win32")
    monkeypatch.setenv("APPDATA", str(tmp_path / "AppData" / "Roaming"))
    assert ds.settings_path() == tmp_path / "AppData" / "Roaming" / "AnomalyDetector" / "settings.json"


def test_settings_path_windows_localappdata_fallback(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("TZ_SETTINGS_PATH", raising=False)
    monkeypatch.setattr(ds.sys, "platform", "win32")
    monkeypatch.delenv("APPDATA", raising=False)
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    assert ds.settings_path() == tmp_path / "Local" / "AnomalyDetector" / "settings.json"


def test_settings_path_linux_xdg(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("TZ_SETTINGS_PATH", raising=False)
    monkeypatch.setattr(ds.sys, "platform", "linux")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    assert ds.settings_path() == tmp_path / "cfg" / "anomaly-detector" / "settings.json"


def test_settings_path_linux_default(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("TZ_SETTINGS_PATH", raising=False)
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setattr(ds.sys, "platform", "linux")
    monkeypatch.setattr(ds.Path, "home", lambda: tmp_path)
    assert ds.settings_path() == tmp_path / ".config" / "anomaly-detector" / "settings.json"


def test_settings_path_macos(monkeypatch, tmp_path) -> None:
    monkeypatch.delenv("TZ_SETTINGS_PATH", raising=False)
    monkeypatch.setattr(ds.sys, "platform", "darwin")
    monkeypatch.setattr(ds.Path, "home", lambda: tmp_path)
    assert ds.settings_path() == (
        tmp_path / "Library" / "Application Support" / "anomaly-detector" / "settings.json"
    )


def test_settings_path_env_override(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("TZ_SETTINGS_PATH", str(tmp_path / "custom.json"))
    assert ds.settings_path() == tmp_path / "custom.json"


# ---------- чтение/запись ----------


def test_defaults_when_missing(settings_tmp) -> None:
    settings = ds.load_settings()
    assert settings == ds.DEFAULT_SETTINGS
    assert settings["window"]["width"] == 1440


def test_corrupted_file_returns_defaults(settings_tmp) -> None:
    settings_tmp.parent.mkdir(parents=True)
    settings_tmp.write_text("{не json", encoding="utf-8")
    assert ds.load_settings() == ds.DEFAULT_SETTINGS
    settings_tmp.write_text("[1, 2, 3]", encoding="utf-8")
    assert ds.load_settings() == ds.DEFAULT_SETTINGS


def test_save_load_roundtrip(settings_tmp) -> None:
    assert ds.save_settings({"mode": "light", "last_data": "/tmp/x.csv"}) is True
    settings = ds.load_settings()
    assert settings["mode"] == "light"
    assert settings["last_data"] == "/tmp/x.csv"
    assert settings["minimize_to_tray"] is True  # defaults дополнены
    # патч окна сливается, а не заменяет целиком
    ds.save_settings({"window": {"width": 1200}})
    assert ds.load_settings()["window"] == {"width": 1200, "height": 920}
    # файл — валидный JSON в профиле
    assert json.loads(settings_tmp.read_text(encoding="utf-8"))["mode"] == "light"


def test_save_readonly_returns_false(monkeypatch, tmp_path) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("file, not dir", encoding="utf-8")
    monkeypatch.setenv("TZ_SETTINGS_PATH", str(blocker / "settings.json"))
    assert ds.save_settings({"mode": "light"}) is False


# ---------- интеграция с desktop_window ----------


def test_init_backend_applies_mode_and_last_data(monkeypatch, tmp_path, settings_tmp) -> None:
    csv = _csv(tmp_path)
    ds.save_settings({"mode": "light", "last_data": csv})
    monkeypatch.setattr(dw.backend, "setup_logging", lambda: None)
    monkeypatch.setattr(dw.backend, "APP_MODE", "full")
    monkeypatch.setattr(dw.backend, "MODEL", {})
    monkeypatch.setattr(dw.backend, "STATE", dict(dw.backend.STATE))
    args = types.SimpleNamespace(model=None, meta=None, data=None)
    dw.init_backend(args)
    assert dw.backend.APP_MODE == "light"
    assert args.data == csv
    assert dw.backend.STATE["df"] is not None


def test_open_csv_saves_last_data(monkeypatch, tmp_path) -> None:
    fake, window = _install_fake_webview(monkeypatch)
    csv = _csv(tmp_path)
    monkeypatch.setitem(dw.backend.STATE, "df", None)
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    window.next_dialog = (csv,)
    _action(sections, "Файл", "Открыть CSV…").callback()
    assert ds.load_settings()["last_data"] == csv


def test_mode_toggle_persists(monkeypatch) -> None:
    monkeypatch.setattr(dw.backend, "APP_MODE", dw.backend.APP_MODE)
    fake, _ = _install_fake_webview(monkeypatch)
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    _action(sections, "Настройки", "Режим: Полный ↔ Лёгкий").callback()
    assert ds.load_settings()["mode"] == "light"
    _action(sections, "Настройки", "Режим: Полный ↔ Лёгкий").callback()
    assert ds.load_settings()["mode"] == "full"


def test_window_size_from_profile_and_saved_on_exit(monkeypatch, settings_tmp) -> None:
    ds.save_settings({"window": {"width": 1200, "height": 800}})
    fake, window = _install_fake_webview(monkeypatch)
    original_start = fake.start

    def start(**kwargs):
        original_start(**kwargs)
        # пользователь изменил размер окна — событие resized
        for handler in window.events.resized.handlers:
            handler(1300, 850)

    fake.start = start
    dw.run_window_mode("http://x")
    _, _, kwargs = fake.created[0]
    assert kwargs["width"] == 1200 and kwargs["height"] == 800
    assert ds.load_settings()["window"] == {"width": 1300, "height": 850}


def test_minimize_setting_off_allows_close(monkeypatch) -> None:
    from test_desktop_tray import _install_fake_tray
    from test_desktop_window import FakeWindow

    _install_fake_tray(monkeypatch)
    ds.save_settings({"minimize_to_tray": False})
    tray = dw.TrayController(FakeWindow())
    tray.start()
    assert tray.on_closing() is True  # закрытие не отменяется
    tray.stop()


def test_menu_minimize_toggle_persists(monkeypatch) -> None:
    fake, window = _install_fake_webview(monkeypatch)
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    action = _action(sections, "Настройки", "Сворачивать в трей при закрытии")
    action.callback()
    assert ds.load_settings()["minimize_to_tray"] is False
    assert any("выключено" in code for code in window.js)
    action.callback()
    assert ds.load_settings()["minimize_to_tray"] is True
