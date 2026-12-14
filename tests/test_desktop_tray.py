"""F-DSK-06: системный трей — сворачивание + уведомления об аномалиях.

pystray и PIL подменяются фейковыми модулями (headless-среда): проверяются
создание иконки с меню, сворачивание/восстановление окна, отмена закрытия,
выход через трей, обновление подсказки иконки по хуку алертинга и
graceful-режим без pystray.
"""
from __future__ import annotations

import sys
import types

import pandas as pd
import pytest

import desktop_app
import desktop_window as dw
from test_desktop_window import FakeWindow, _install_fake_webview, _menu_sections, _action


@pytest.fixture(autouse=True)
def restore_hook():
    yield
    desktop_app.ON_ALERT_HOOK = None


def _install_fake_tray(monkeypatch, icon_error: Exception | None = None):
    fake = types.ModuleType("pystray")
    fake.icons: list = []

    class MenuItem:
        def __init__(self, text, callback, default=False):
            self.text = text
            self.callback = callback
            self.default = default

    class Menu:
        def __init__(self, *items):
            self.items = items

    class Icon:
        def __init__(self, name, image, title, menu):
            self.name = name
            self.image = image
            self.title = title
            self.menu = menu
            self.detached = False
            self.stopped = False
            fake.icons.append(self)

        def run_detached(self):
            if icon_error is not None:
                raise icon_error
            self.detached = True

        def stop(self):
            self.stopped = True

    fake.MenuItem = MenuItem
    fake.Menu = Menu
    fake.Icon = Icon
    monkeypatch.setitem(sys.modules, "pystray", fake)

    pil = types.ModuleType("PIL")
    image_mod = types.ModuleType("PIL.Image")
    draw_mod = types.ModuleType("PIL.ImageDraw")

    class FakeImage:
        def __init__(self, size):
            self.size = size

    image_mod.new = lambda mode, size, color: FakeImage(size)
    image_mod.open = lambda path: FakeImage((64, 64))

    class FakeDraw:
        def __init__(self, image):
            self.image = image

        def ellipse(self, *args, **kwargs):
            pass

    draw_mod.Draw = FakeDraw
    pil.Image = image_mod
    pil.ImageDraw = draw_mod
    monkeypatch.setitem(sys.modules, "PIL", pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", image_mod)
    monkeypatch.setitem(sys.modules, "PIL.ImageDraw", draw_mod)
    return fake


# ---------- запуск трея ----------


def test_tray_starts_with_menu(monkeypatch) -> None:
    fake = _install_fake_tray(monkeypatch)
    window = FakeWindow()
    tray = dw.TrayController(window)
    assert tray.start() is True
    assert tray.available
    icon = fake.icons[0]
    assert icon.detached
    assert icon.title == dw.APP_TITLE
    texts = [item.text for item in icon.menu.items]
    assert texts == ["Открыть дашборд", "Выход"]
    assert icon.menu.items[0].default is True
    assert desktop_app.ON_ALERT_HOOK == tray.on_anomaly
    tray.stop()


def test_tray_unavailable_without_pystray(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "pystray", None)
    lines: list[str] = []
    monkeypatch.setattr(dw.backend, "log", lambda msg: lines.append(msg))
    tray = dw.TrayController(FakeWindow())
    assert tray.start() is False
    assert not tray.available
    assert any("pystray" in line for line in lines)
    # закрытие окна без трея завершает приложение как обычно
    assert tray.on_closing() is True


def test_tray_import_failure_headless_graceful(monkeypatch) -> None:
    """import pystray бросает не-ImportError (Xlib.DisplayNameError без DISPLAY)."""
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pystray":
            raise RuntimeError('Bad display name ""')
        return real_import(name, *args, **kwargs)

    monkeypatch.delitem(sys.modules, "pystray", raising=False)
    monkeypatch.setattr(builtins, "__import__", fake_import)
    lines: list[str] = []
    monkeypatch.setattr(dw.backend, "log", lambda msg: lines.append(msg))
    tray = dw.TrayController(FakeWindow())
    assert tray.start() is False
    assert not tray.available
    assert tray.on_closing() is True
    assert any("графической сессии" in line for line in lines)


def test_tray_icon_failure_graceful(monkeypatch) -> None:
    _install_fake_tray(monkeypatch, icon_error=RuntimeError("no system tray"))
    lines: list[str] = []
    monkeypatch.setattr(dw.backend, "log", lambda msg: lines.append(msg))
    tray = dw.TrayController(FakeWindow())
    assert tray.start() is False
    assert tray.on_closing() is True
    assert any("недоступен" in line for line in lines)


# ---------- сворачивание / восстановление / выход ----------


def test_closing_hides_to_tray_and_cancels(monkeypatch) -> None:
    _install_fake_tray(monkeypatch)
    window = FakeWindow()
    tray = dw.TrayController(window)
    tray.start()
    assert tray.on_closing() is False  # закрытие отменено
    assert window.hidden is True
    tray.show_window()
    assert window.hidden is False and window.show_calls == 1
    tray.stop()


def test_minimize_event_hides_to_tray(monkeypatch) -> None:
    fake = _install_fake_tray(monkeypatch)
    fake_webview, window = _install_fake_webview(monkeypatch)
    original_start = fake_webview.start

    def start(**kwargs):
        # событие «свернуть» приходит, пока окно открыто (внутри webview.start)
        assert window.events.closing.handlers and window.events.minimized.handlers
        for handler in window.events.minimized.handlers:
            handler()
        original_start(**kwargs)

    fake_webview.start = start
    dw.run_window_mode("http://x")
    assert window.hidden is True
    assert fake.icons[0].stopped is True  # tray.stop() после закрытия окна


def test_quit_from_tray_destroys_window(monkeypatch) -> None:
    fake = _install_fake_tray(monkeypatch)
    window = FakeWindow()
    tray = dw.TrayController(window)
    tray.start()
    icon = fake.icons[0]
    quit_item = icon.menu.items[1]
    quit_item.callback()
    assert window.destroyed is True
    assert icon.stopped is True
    assert desktop_app.ON_ALERT_HOOK is None
    # после выхода закрытие окна больше не отменяется
    assert tray.on_closing() is True


def test_view_menu_minimize_item(monkeypatch) -> None:
    _install_fake_tray(monkeypatch)
    fake, window = _install_fake_webview(monkeypatch)
    original_start = fake.start

    def start(**kwargs):
        original_start(**kwargs)
        # действие меню вызывается, пока окно открыто (трей активен)
        sections = _menu_sections(fake)
        _action(sections, "Вид", "Свернуть в трей").callback()

    fake.start = start
    dw.run_window_mode("http://x")
    assert window.hidden is True


# ---------- уведомления об аномалиях ----------


def test_anomaly_hook_updates_icon_title(monkeypatch) -> None:
    fake = _install_fake_tray(monkeypatch)
    tray = dw.TrayController(FakeWindow())
    tray.start()
    desktop_app.ON_ALERT_HOOK(
        {"service": "checkout", "anomaly_type": "spike"}, None
    )
    assert "checkout" in fake.icons[0].title
    assert "spike" in fake.icons[0].title
    tray.stop()


def test_dispatch_calls_tray_hook(monkeypatch) -> None:
    """Хук вызывается после доставки алерта в _dispatch_point_alerts."""
    calls: list[tuple] = []
    monkeypatch.setattr(
        desktop_app, "ON_ALERT_HOOK", lambda alert, delivery: calls.append((alert, delivery))
    )
    monkeypatch.setattr(
        desktop_app,
        "ALERT_MANAGER",
        types.SimpleNamespace(
            dispatch=lambda alert: types.SimpleNamespace(suppressed=False, ok=True)
        ),
    )
    df = pd.DataFrame(
        [{"timestamp": "2026-12-14T12:00:00", "service": "checkout", "score": 0.5}]
    )
    points = [{"p": 1, "s": 0.5, "f": "cpu_percent"}]
    summary = desktop_app._dispatch_point_alerts(df, points, threshold=0.1)
    assert summary["sent"] == 1
    assert calls and calls[0][0]["service"] == "checkout"


def test_hook_error_does_not_break_detection(monkeypatch) -> None:
    def broken(alert, delivery):
        raise RuntimeError("трей сломан")

    monkeypatch.setattr(desktop_app, "ON_ALERT_HOOK", broken)
    monkeypatch.setattr(
        desktop_app,
        "ALERT_MANAGER",
        types.SimpleNamespace(
            dispatch=lambda alert: types.SimpleNamespace(suppressed=False, ok=True)
        ),
    )
    df = pd.DataFrame([{"timestamp": "2026-12-14T12:00:00", "score": 0.5}])
    summary = desktop_app._dispatch_point_alerts(df, [{"p": 1, "s": 0.5}], threshold=0.1)
    assert summary["sent"] == 1
