"""F-DSK-01/03/08: нативное окно pywebview, системные диалоги, fallback.

pywebview подменяется фейковым модулем (headless-среда): проверяются
создание окна с URL дашборда, структура меню, действия меню (открытие CSV
и сохранение отчёта через системные диалоги), запасной режим браузера.
"""
from __future__ import annotations

import sys
import types

import pytest

import desktop_app as backend
import desktop_window as dw
from src.data import FEATURES
from src.generator import generate_telemetry


# ---------- фейковый pywebview ----------


class FakeEvent:
    """Событие pywebview: обработчики добавляются через +=."""

    def __init__(self) -> None:
        self.handlers: list = []

    def __iadd__(self, handler):
        self.handlers.append(handler)
        return self


class FakeWindow:
    def __init__(self) -> None:
        self.js: list[str] = []
        self.dialogs: list[tuple] = []
        self.next_dialog = None
        self.destroyed = False
        self.hidden = False
        self.show_calls = 0
        self.events = types.SimpleNamespace(
            closing=FakeEvent(), minimized=FakeEvent(), resized=FakeEvent()
        )

    def hide(self) -> None:
        self.hidden = True

    def show(self) -> None:
        self.hidden = False
        self.show_calls += 1

    def evaluate_js(self, code: str):
        self.js.append(code)
        return None

    def create_file_dialog(self, kind, **kwargs):
        self.dialogs.append((kind, kwargs))
        return self.next_dialog

    def destroy(self) -> None:
        self.destroyed = True


def _install_fake_webview(monkeypatch, start_error: Exception | None = None):
    fake = types.ModuleType("webview")
    fake.OPEN_DIALOG = "OPEN"
    fake.SAVE_DIALOG = "SAVE"
    fake.created: list[tuple] = []
    fake.start_kwargs: dict = {}
    window = FakeWindow()

    def create_window(title, url, **kwargs):
        fake.created.append((title, url, kwargs))
        return window

    def start(**kwargs):
        fake.start_kwargs.update(kwargs)
        if start_error is not None:
            raise start_error

    fake.create_window = create_window
    fake.start = start

    menu_mod = types.ModuleType("webview.menu")

    class MenuAction:
        def __init__(self, label, callback):
            self.label = label
            self.callback = callback

    class MenuSeparator:
        pass

    class MenuSection:
        def __init__(self, title, items):
            self.title = title
            self.items = items

    class Menu:
        def __init__(self, title, items=None):
            self.title = title
            self.items = items if items is not None else title

        def __iter__(self):
            return iter(self.items)

    menu_mod.Menu = Menu
    menu_mod.MenuAction = MenuAction
    menu_mod.MenuSeparator = MenuSeparator
    menu_mod.MenuSection = MenuSection
    fake.menu = menu_mod

    monkeypatch.setitem(sys.modules, "webview", fake)
    monkeypatch.setitem(sys.modules, "webview.menu", menu_mod)
    return fake, window


def _menu_sections(fake):
    menu = fake.start_kwargs["menu"]
    if isinstance(menu, list):  # pywebview 5.x
        return {item.title: item.items for item in menu}
    return {section.title: section.items for section in menu}


def _action(sections, title, label):
    for item in sections[title]:
        if getattr(item, "label", None) == label:
            return item
    raise AssertionError(f"нет пункта «{label}» в меню «{title}»")


def _csv(tmp) -> str:
    df = generate_telemetry(days=1, start="2026-03-01", seed=11)
    df["score"] = 0.1  # готовые оценки: модель для загрузки не нужна
    path = tmp / "telemetry.csv"
    df.to_csv(path, index=False)
    return str(path)


# ---------- F-DSK-01: нативное окно ----------


def test_window_created_with_dashboard_url(monkeypatch) -> None:
    fake, window = _install_fake_webview(monkeypatch)
    assert dw.run_window_mode("http://127.0.0.1:5000") is True
    title, url, kwargs = fake.created[0]
    assert title == dw.APP_TITLE
    assert url == "http://127.0.0.1:5000"
    assert kwargs["width"] >= 1080 and kwargs["height"] >= 680
    assert "menu" in fake.start_kwargs


def test_menu_has_standard_sections(monkeypatch) -> None:
    fake, _ = _install_fake_webview(monkeypatch)
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    assert {"Файл", "Вид", "Справка"} <= set(sections)
    assert _action(sections, "Файл", "Открыть CSV…")
    assert _action(sections, "Файл", "Выход")
    assert _action(sections, "Вид", "Обновить")
    assert _action(sections, "Справка", "О программе")


def test_quit_and_reload_actions(monkeypatch) -> None:
    fake, window = _install_fake_webview(monkeypatch)
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    _action(sections, "Вид", "Обновить").callback()
    assert "location.reload()" in window.js
    _action(sections, "Файл", "Выход").callback()
    assert window.destroyed is True


# ---------- F-DSK-02: меню Файл/Вид/Настройки/Справка ----------


def test_menu_has_settings_section(monkeypatch) -> None:
    fake, _ = _install_fake_webview(monkeypatch)
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    assert {"Файл", "Вид", "Настройки", "Справка"} <= set(sections)
    for label in (
        "Порог обнаружения…", "Алерты…", "Источники данных…",
        "Дрейф данных…", "Переобучение…",
    ):
        assert _action(sections, "Настройки", label)
    assert _action(sections, "Файл", "Экспорт результатов (CSV)…")
    assert _action(sections, "Справка", "Руководство пользователя")
    assert _action(sections, "Справка", "Журнал приложения")


def test_settings_navigation_scrolls_to_cards(monkeypatch) -> None:
    fake, window = _install_fake_webview(monkeypatch)
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    pairs = {
        "Порог обнаружения…": "thresholdCard",
        "Алерты…": "alertsCard",
        "Источники данных…": "sourcesCard",
        "Дрейф данных…": "driftCard",
        "Переобучение…": "retrainCard",
    }
    for label, card in pairs.items():
        _action(sections, "Настройки", label).callback()
        assert f'focusCard("{card}")' in window.js


def test_export_results_uses_native_dialog(monkeypatch, tmp_path) -> None:
    fake, window = _install_fake_webview(monkeypatch)
    csv = _csv(tmp_path)
    backend.load_data(csv)
    dest = tmp_path / "results.csv"
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    window.next_dialog = str(dest)
    _action(sections, "Файл", "Экспорт результатов (CSV)…").callback()
    kind, kwargs = window.dialogs[0]
    assert kind == "SAVE"
    assert kwargs["save_filename"] == "detections.csv"
    assert dest.exists()
    header = dest.read_text(encoding="utf-8").splitlines()[0]
    assert "timestamp" in header and "score" in header


def test_export_results_without_data_shows_alert(monkeypatch, tmp_path) -> None:
    fake, window = _install_fake_webview(monkeypatch)
    monkeypatch.setitem(backend.STATE, "df", None)
    dest = tmp_path / "results.csv"
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    window.next_dialog = str(dest)
    _action(sections, "Файл", "Экспорт результатов (CSV)…").callback()
    assert not dest.exists()
    assert any("alert(" in code for code in window.js)


def test_help_opens_guide_and_log(monkeypatch, tmp_path) -> None:
    fake, window = _install_fake_webview(monkeypatch)
    opened: list[str] = []
    monkeypatch.setattr(dw.webbrowser, "open", lambda uri: opened.append(uri))
    log_file = tmp_path / "app.log"
    log_file.write_text("log", encoding="utf-8")
    monkeypatch.setattr(backend, "LOG_PATH", log_file)
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    _action(sections, "Справка", "Руководство пользователя").callback()
    assert opened and opened[0].startswith("file://")
    from urllib.parse import unquote
    assert "Руководство_пользователя" in unquote(opened[0])
    _action(sections, "Справка", "Журнал приложения").callback()
    assert opened[1] == log_file.resolve().as_uri()


def test_help_missing_log_shows_alert(monkeypatch) -> None:
    fake, window = _install_fake_webview(monkeypatch)
    monkeypatch.setattr(backend, "LOG_PATH", None)
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    _action(sections, "Справка", "Журнал приложения").callback()
    assert any("alert(" in code for code in window.js)


def test_template_has_focus_card_and_card_ids() -> None:
    html = (dw.BASE_DIR / "web" / "templates" / "index.html").read_text(encoding="utf-8")
    assert "function focusCard(id)" in html
    for card in ("thresholdCard", "alertsCard", "sourcesCard", "driftCard", "retrainCard"):
        assert f'id="{card}"' in html


# ---------- F-DSK-03: системные диалоги ----------


def test_open_csv_uses_native_dialog(monkeypatch, tmp_path) -> None:
    fake, window = _install_fake_webview(monkeypatch)
    csv = _csv(tmp_path)
    monkeypatch.setitem(backend.STATE, "df", None)
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    window.next_dialog = (csv,)
    _action(sections, "Файл", "Открыть CSV…").callback()
    kind, kwargs = window.dialogs[0]
    assert kind == "OPEN"
    assert "CSV (*.csv)" in kwargs["file_types"]
    assert backend.STATE["df"] is not None
    assert len(backend.STATE["df"]) == 1440
    assert "location.reload()" in window.js


def test_save_report_uses_native_dialog(monkeypatch, tmp_path) -> None:
    fake, window = _install_fake_webview(monkeypatch)
    monkeypatch.setattr(dw, "BASE_DIR", tmp_path)
    monkeypatch.setattr(dw.backend, "DATA_DIR", tmp_path)
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "report.md").write_text("# отчёт", encoding="utf-8")
    dest = tmp_path / "saved.md"
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    window.next_dialog = str(dest)
    _action(sections, "Файл", "Сохранить отчёт (report.md)…").callback()
    kind, kwargs = window.dialogs[0]
    assert kind == "SAVE"
    assert kwargs["save_filename"] == "report.md"
    assert dest.read_text(encoding="utf-8") == "# отчёт"


def test_save_report_missing_shows_alert(monkeypatch, tmp_path) -> None:
    fake, window = _install_fake_webview(monkeypatch)
    monkeypatch.setattr(dw, "BASE_DIR", tmp_path)
    monkeypatch.setattr(dw.backend, "DATA_DIR", tmp_path)
    dw.run_window_mode("http://x")
    sections = _menu_sections(fake)
    _action(sections, "Файл", "Сохранить отчёт (report.md)…").callback()
    assert window.dialogs == []  # диалог не открывается без отчёта
    assert any("alert(" in code for code in window.js)


# ---------- F-DSK-08: fallback на браузер ----------


def test_fallback_when_pywebview_missing(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "webview", None)  # import → ImportError
    assert dw.run_window_mode("http://x") is False


def test_fallback_when_window_start_fails(monkeypatch) -> None:
    _install_fake_webview(monkeypatch, start_error=RuntimeError("no WebView2"))
    assert dw.run_window_mode("http://x") is False


def test_fallback_reason_recorded(monkeypatch) -> None:
    monkeypatch.setitem(sys.modules, "webview", None)
    assert dw.run_window_mode("http://x") is False
    assert dw.FALLBACK_REASON  # причина сохранена для уведомления


def test_fallback_notification_toast_and_banner_url(monkeypatch) -> None:
    """F-DSK-08: уведомление = журнал + нативный toast + ?fallback= для баннера."""
    shown: list[tuple] = []

    class FakeToast:
        def __init__(self, **kwargs) -> None:
            pass

        def show(self, title, body):
            shown.append((title, body))
            return types.SimpleNamespace(ok=True, detail="")

    monkeypatch.setattr(dw, "ToastChannel", FakeToast)
    opened: list[str] = []
    monkeypatch.setattr(backend, "_open_browser_later", lambda url: opened.append(url))

    def stop(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(dw.time, "sleep", stop)
    dw.run_browser_mode(
        "http://127.0.0.1:5000", open_browser=True,
        fallback_reason="pywebview не установлен",
    )
    assert shown and "браузере" in shown[0][1]
    assert opened and "fallback=" in opened[0]
    assert opened[0].startswith("http://127.0.0.1:5000?")


def test_browser_mode_without_fallback_has_no_notification(monkeypatch) -> None:
    shown: list[tuple] = []
    monkeypatch.setattr(
        dw, "notify_fallback", lambda reason: shown.append(reason)
    )
    opened: list[str] = []
    monkeypatch.setattr(backend, "_open_browser_later", lambda url: opened.append(url))

    def stop(_seconds):
        raise KeyboardInterrupt

    monkeypatch.setattr(dw.time, "sleep", stop)
    dw.run_browser_mode("http://127.0.0.1:5000", open_browser=True)
    assert shown == []
    assert opened == ["http://127.0.0.1:5000"]


def test_template_has_fallback_banner() -> None:
    html = (dw.BASE_DIR / "web" / "templates" / "index.html").read_text(encoding="utf-8")
    assert "fallbackBanner" in html and "fallbackReason" in html
    assert "URLSearchParams(location.search).get('fallback')" in html


def test_toast_show_custom_message(monkeypatch) -> None:
    """ToastChannel.show: произвольный заголовок/текст (сервисные уведомления)."""
    import subprocess

    from src.alerting import toast as toast_mod
    from src.alerting.toast import ToastChannel

    monkeypatch.setattr(toast_mod.shutil, "which", lambda name: f"/usr/bin/{name}")
    calls: list[list[str]] = []

    def runner(argv, timeout):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    result = ToastChannel(runner=runner, platform="linux").show("Заголовок", "Текст")
    assert result.ok
    assert calls[0][-2:] == ["Заголовок", "Текст"]


# ---------- инициализация бэкенда ----------


def test_init_backend_loads_default_model_and_data(monkeypatch, tmp_path) -> None:
    csv = _csv(tmp_path)
    monkeypatch.setattr(backend, "MODEL", {})
    monkeypatch.setitem(backend.STATE, "df", None)
    args = types.SimpleNamespace(model=None, meta=None, data=csv)
    dw.init_backend(args)
    assert backend.MODEL  # default ONNX загружена (F-MSV-02)
    assert backend.STATE["df"] is not None
    assert set(FEATURES) <= set(backend.STATE["df"].columns)


def test_init_backend_missing_data_file(monkeypatch, tmp_path) -> None:
    args = types.SimpleNamespace(model=None, meta=None, data=str(tmp_path / "no.csv"))
    with pytest.raises(SystemExit):
        dw.init_backend(args)
