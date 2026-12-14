#!/usr/bin/env python3
"""Нативное десктопное приложение: отдельное окно с дашбордом аномалий.

Интерфейс открывается в собственном окне системы (pywebview / WebView2),
с меню «Файл / Вид / Справка» — браузер не нужен. Вся функциональность
дашборда (графики, KPI, таблица событий, загрузка CSV, онлайн-обнаружение
через ONNX Runtime) работает внутри окна: Flask-бэкенд из ``desktop_app.py``
запускается в фоновом потоке на локальном порту.

Запуск:
    python desktop_window.py                 # окно приложения
    python desktop_window.py --browser       # запасной режим: в браузере
    python desktop_window.py --data reports/detections.csv --port 5000

Если pywebview не установлен или оконный режим недоступен (например, нет
WebView2 Runtime), приложение автоматически переключается на браузер.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import threading
import time
import urllib.parse
import webbrowser
from pathlib import Path

import desktop_app as backend
from src.alerting.toast import ToastChannel
from src.desktop_settings import load_settings, save_settings

BASE_DIR = backend.BASE_DIR
APP_TITLE = "Обнаружение аномалий в телеметрии"

# F-DSK-08: причина последнего перехода в запасной режим (для уведомления)
FALLBACK_REASON: str | None = None


# --- инициализация бэкенда (модель + данные), как в desktop_app.main() ------


def init_backend(args: argparse.Namespace) -> None:
    backend.setup_logging()
    # F-DSK-07: настройки профиля пользователя (режим, последний CSV)
    settings = load_settings()
    mode = settings.get("mode")
    if mode == "light":
        backend.APP_MODE = "light"
    elif mode == "full" and backend.full_mode_available():
        backend.APP_MODE = "full"
    if not args.data:
        last_data = settings.get("last_data")
        if last_data and Path(last_data).exists():
            args.data = last_data
            backend.log(f"Данные из профиля настроек: {last_data}")
    if backend.APP_MODE == "full":
        backend.log("Режим «Полный»: PyTorch доступен (обучение, полный цикл, переобучение).")
    else:
        backend.log(
            "Режим «Лёгкий» (ONNX only): PyTorch не найден или режим выбран вручную — "
            "обучение и полный цикл недоступны, детекция работает через ONNX Runtime."
        )
    model_path, meta_path = backend.resolve_model_args(args.model, args.meta)
    if model_path.exists() and meta_path.exists():
        try:
            backend.MODEL = backend.load_onnx_model(model_path, meta_path)
            backend.log(f"ONNX-модель: {model_path.name} (окно {backend.MODEL['window']} мин)")
        except ImportError as exc:
            backend.log(f"ВНИМАНИЕ: {exc}")
            backend.log("Онлайн-обнаружение недоступно. Установите onnxruntime.")
        except Exception as exc:  # noqa: BLE001 - не валим приложение из-за модели
            backend.log(f"ВНИМАНИЕ: не удалось загрузить ONNX-модель: {exc}")
    else:
        backend.log("Внимание: ONNX-модель не найдена, онлайн-обнаружение недоступно.")

    if args.data:
        data_path = Path(args.data)
        if not data_path.exists():
            raise SystemExit(f"Файл данных не найден: {data_path}")
    else:
        data_path = next(
            (
                candidate
                for candidate in (
                    backend.DATA_DIR / "reports" / "detections.csv",
                    backend.DATA_DIR / "data" / "telemetry.csv",
                    BASE_DIR / "data" / "telemetry.csv",  # пример из бандла
                )
                if candidate.exists()
            ),
            None,
        )
    if data_path is not None:
        try:
            backend.load_data(data_path)
            backend.log(f"Данные: {data_path} ({len(backend.STATE['df'])} точек)")
        except (ValueError, OSError) as exc:
            backend.log(f"Данные не загружены: {exc}")
    else:
        backend.log("Данные не загружены: откройте CSV через меню «Файл → Открыть CSV…».")


def start_server(host: str, port: int) -> str:
    """Запускает Flask в фоновом потоке и ждёт готовности порта."""
    port = backend._free_port(port)
    url = f"http://{host}:{port}"

    def serve() -> None:
        backend.app.run(
            host=host, port=port, debug=False, use_reloader=False, threaded=True
        )

    thread = threading.Thread(target=serve, daemon=True, name="flask-backend")
    thread.start()

    deadline = time.time() + 20.0
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                break
        except OSError:
            time.sleep(0.1)
    else:
        raise RuntimeError("Не удалось запустить внутренний веб-сервер приложения")
    backend.log(f"Внутренний сервер приложения: {url}")
    return url


# --- запасной режим: браузер -------------------------------------------------


def notify_fallback(reason: str) -> None:
    """F-DSK-08: уведомление о переходе в браузер — журнал + нативный toast ОС."""
    backend.log(f"Оконный режим недоступен: {reason}")
    backend.log("Дашборд открыт в браузере — функциональность идентична нативному окну.")
    try:
        result = ToastChannel(timeout=3.0).show(
            "Оконный режим недоступен",
            f"{reason}. Дашборд открыт в браузере.",
        )
        if not result.ok:
            backend.log(f"OS-уведомление не показано: {result.detail}")
    except Exception as exc:  # noqa: BLE001 - уведомление не должно ронять запуск
        backend.log(f"OS-уведомление не показано: {exc}")


def run_browser_mode(
    url: str, open_browser: bool, fallback_reason: str | None = None
) -> None:
    target = url
    if fallback_reason:
        # F-DSK-08: видимое уведомление — toast ОС + баннер в самом дашборде
        notify_fallback(fallback_reason)
        sep = "&" if "?" in url else "?"
        target = url + sep + "fallback=" + urllib.parse.quote(fallback_reason, safe="")
    backend.log(f"Дашборд запущен: {target}")
    backend.log("Для остановки закройте это окно или нажмите Ctrl+C.")
    if open_browser:
        backend._open_browser_later(target)
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        pass


# --- системный трей (F-DSK-06) ----------------------------------------------


class TrayController:
    """Системный трей: сворачивание окна + уведомления об аномалиях.

    pystray + Pillow — опциональные зависимости: без них окно работает
    обычно (закрытие завершает приложение), в журнал пишется подсказка.
    Нативные toast об аномалиях отправляет канал алертинга (F-ALR-05);
    трей дополнительно обновляет подсказку иконки последним событием.
    """

    def __init__(self, window) -> None:
        self.window = window
        self.icon = None
        self.available = False
        self._exiting = False

    def _make_image(self):
        from PIL import Image, ImageDraw

        png = BASE_DIR / "assets" / "app.png"
        if png.exists():
            return Image.open(png)
        image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        draw.ellipse((4, 4, 60, 60), fill=(15, 118, 110, 255))
        draw.ellipse((22, 22, 42, 42), fill=(255, 255, 255, 255))
        return image

    def start(self) -> bool:
        if os.environ.get("TZ_TRAY", "1").strip() == "0":
            # headless-окружения (CI, серверы без GUI): трей не нужен
            backend.log("Системный трей отключён переменной окружения TZ_TRAY=0.")
            return False
        try:
            import pystray
        except ImportError:
            backend.log(
                "Системный трей недоступен: python -m pip install pystray pillow"
            )
            return False
        except Exception as exc:  # noqa: BLE001 - headless: pystray есть, но нет X/GUI
            # import pystray на Linux без DISPLAY бросает Xlib.error.DisplayNameError
            backend.log(f"Системный трей недоступен (нет графической сессии): {exc}")
            return False
        try:
            image = self._make_image()
            menu = pystray.Menu(
                pystray.MenuItem("Открыть дашборд", self.show_window, default=True),
                pystray.MenuItem("Выход", self.quit_app),
            )
            self.icon = pystray.Icon("anomaly-detector", image, APP_TITLE, menu)
            self.icon.run_detached()
        except Exception as exc:  # noqa: BLE001 - нет GUI/трея → обычный режим
            backend.log(f"Системный трей недоступен: {exc}")
            self.icon = None
            return False
        self.available = True
        backend.ON_ALERT_HOOK = self.on_anomaly
        backend.log("Системный трей включён: закрытие окна сворачивает приложение в трей.")
        return True

    def hide_to_tray(self) -> None:
        if not self.available:
            backend.log("Системный трей недоступен — окно не свёрнуто в трей.")
            return
        self.window.hide()
        backend.log("Окно свёрнуто в трей. Откройте иконку двойным щелчком.")

    def show_window(self, icon=None, item=None) -> None:
        self.window.show()

    def on_anomaly(self, alert: dict, delivery=None) -> None:
        """Хук алертинга: подсказка иконки трея — последняя аномалия."""
        if self.icon is None:
            return
        service = alert.get("service", "default")
        atype = alert.get("anomaly_type", "anomaly")
        self.icon.title = f"{APP_TITLE} — аномалия: {service} / {atype}"

    def on_closing(self) -> bool:
        """Обработчик closing pywebview: False отменяет закрытие (в трей)."""
        if (
            self.available
            and not self._exiting
            and load_settings().get("minimize_to_tray", True)
        ):
            self.hide_to_tray()
            return False
        return True

    def quit_app(self, icon=None, item=None) -> None:
        self._exiting = True
        self.stop()
        self.window.destroy()

    def stop(self) -> None:
        if backend.ON_ALERT_HOOK == self.on_anomaly:
            backend.ON_ALERT_HOOK = None
        if self.icon is not None:
            try:
                self.icon.stop()
            except Exception:  # noqa: BLE001
                pass
            self.icon = None
        self.available = False


# --- основной режим: нативное окно -------------------------------------------


def run_window_mode(url: str) -> bool:
    """Открывает нативное окно. True — окно отработало и закрыто пользователем,
    False — оконный режим недоступен, нужен запасной (браузер)."""
    global FALLBACK_REASON
    FALLBACK_REASON = None
    try:
        import webview
        from webview.menu import Menu, MenuAction, MenuSeparator
    except ImportError:
        FALLBACK_REASON = "pywebview не установлен"
        backend.log("pywebview не установлен — открываю в браузере.")
        backend.log("Оконный режим включается командой: python -m pip install pywebview")
        return False
    try:  # pywebview 4.x: секции меню; в 5.x/6.x Menu сам имеет заголовок
        from webview.menu import MenuSection
    except ImportError:
        MenuSection = None

    window_size = dict(load_settings()["window"])  # F-DSK-07
    window = webview.create_window(
        APP_TITLE,
        url,
        width=int(window_size.get("width", 1440)),
        height=int(window_size.get("height", 920)),
        min_size=(1080, 680),
        background_color="#f1f5f9",
        text_select=True,
    )

    def on_resized(width, height) -> None:
        window_size.update(width=int(width), height=int(height))

    try:
        window.events.resized += on_resized
    except Exception:  # noqa: BLE001 - старый pywebview без событий
        pass

    tray = TrayController(window)
    tray.start()
    try:
        # закрытие окна → в трей; «свернуть» → тоже в трей (F-DSK-06)
        window.events.closing += tray.on_closing
        window.events.minimized += lambda: tray.hide_to_tray()
    except Exception:  # noqa: BLE001 - старый pywebview без событий
        backend.log("События окна недоступны — сворачивание в трей по кнопке меню.")

    def js_alert(message: str) -> None:
        try:
            window.evaluate_js(f"alert({json.dumps(message, ensure_ascii=False)})")
        except Exception:  # noqa: BLE001
            backend.log(message)

    def open_csv() -> None:
        paths = window.create_file_dialog(
            webview.OPEN_DIALOG, allow_multiple=False, file_types=("CSV (*.csv)",)
        )
        if not paths:
            return
        path = paths[0] if isinstance(paths, (list, tuple)) else paths
        try:
            backend.load_data(path)
            backend.log(f"Данные: {path} ({len(backend.STATE['df'])} точек)")
            save_settings({"last_data": str(path)})  # F-DSK-07
            window.evaluate_js("location.reload()")
        except Exception as exc:  # noqa: BLE001
            js_alert(f"Не удалось открыть CSV:\n{exc}")

    def save_report() -> None:
        src = backend.DATA_DIR / "reports" / "report.md"
        if not src.exists():
            js_alert("Отчёт ещё не построен. Запустите полный цикл: train_and_start.bat")
            return
        dest = window.create_file_dialog(
            webview.SAVE_DIALOG,
            save_filename="report.md",
            file_types=("Markdown (*.md)",),
        )
        if not dest:
            return
        dest_path = dest if isinstance(dest, str) else dest[0]
        try:
            shutil.copyfile(src, dest_path)
            backend.log(f"Отчёт сохранён: {dest_path}")
        except OSError as exc:
            js_alert(f"Не удалось сохранить отчёт:\n{exc}")

    def reload_page() -> None:
        window.evaluate_js("location.reload()")

    def focus_card(card_id: str) -> None:
        """Навигация к карточке функций дашборда (Настройки → раздел)."""
        window.evaluate_js(f"focusCard({json.dumps(card_id)})")

    def save_results_csv() -> None:
        """Экспорт результатов обнаружения через системный диалог сохранения."""
        dest = window.create_file_dialog(
            webview.SAVE_DIALOG,
            save_filename="detections.csv",
            file_types=("CSV (*.csv)",),
        )
        if not dest:
            return
        dest_path = dest if isinstance(dest, str) else dest[0]
        try:
            # тот же CSV, что отдаёт /api/export (колонки, экранирование, фильтр сервиса)
            with backend.app.test_client() as client:
                response = client.get("/api/export")
            if response.status_code != 200:
                payload = response.get_json(silent=True) or {}
                raise ValueError(payload.get("error", f"HTTP {response.status_code}"))
            Path(dest_path).write_bytes(response.data)
            backend.log(f"Результаты сохранены: {dest_path}")
        except Exception as exc:  # noqa: BLE001
            js_alert(f"Не удалось сохранить результаты:\n{exc}")

    def open_external(path: Path | None) -> None:
        """Открывает файл руководства/журнала приложением ОС по умолчанию."""
        if path is None or not Path(path).exists():
            js_alert(f"Файл не найден: {path}")
            return
        webbrowser.open(Path(path).resolve().as_uri())

    def open_guide() -> None:
        open_external(BASE_DIR / "docs" / "Руководство_пользователя.md")

    def open_log() -> None:
        open_external(backend.LOG_PATH)

    def toggle_mode() -> None:
        """F-DSK-05: Полный ↔ Лёгкий; недоступный «Полный» — понятный alert."""
        with backend.app.test_client() as client:
            health = client.get("/api/health").get_json()
            target = "light" if health.get("mode") == "full" else "full"
            response = client.post("/api/mode", json={"mode": target})
            payload = response.get_json()
        if response.status_code != 200:
            js_alert(payload.get("error", f"HTTP {response.status_code}"))
            return
        backend.log(
            f"Режим: {'Полный (PyTorch)' if payload['mode'] == 'full' else 'Лёгкий (ONNX only)'}"
        )
        save_settings({"mode": payload["mode"]})  # F-DSK-07
        window.evaluate_js("location.reload()")

    def toggle_minimize_to_tray() -> None:
        """F-DSK-07: тумблер сворачивания в трей при закрытии окна."""
        value = not bool(load_settings().get("minimize_to_tray", True))
        save_settings({"minimize_to_tray": value})
        js_alert(
            "Сворачивание в трей при закрытии окна: "
            + ("включено" if value else "выключено")
        )

    def about() -> None:
        js_alert(
            f"{APP_TITLE}\nВерсия {backend.APP_VERSION}\n\n"
            "Автоэнкодер + ONNX Runtime: графики, KPI, события, онлайн-проверка.\n"
            f"Журнал: {backend.LOG_PATH}"
        )

    def quit_app() -> None:
        window.destroy()

    file_items = [
        MenuAction("Открыть CSV…", open_csv),
        MenuAction("Сохранить отчёт (report.md)…", save_report),
        MenuAction("Экспорт результатов (CSV)…", save_results_csv),
        MenuSeparator(),
        MenuAction("Выход", quit_app),
    ]
    view_items = [
        MenuAction("Обновить", reload_page),
        MenuAction("Полный цикл…", lambda: focus_card("fullcycleCard")),
        MenuAction("Свернуть в трей", tray.hide_to_tray),
    ]
    # F-DSK-02: «Настройки» — доступ ко всем функциям системы в дашборде
    settings_items = [
        MenuAction("Порог обнаружения…", lambda: focus_card("thresholdCard")),
        MenuAction("Алерты…", lambda: focus_card("alertsCard")),
        MenuAction("Источники данных…", lambda: focus_card("sourcesCard")),
        MenuAction("Дрейф данных…", lambda: focus_card("driftCard")),
        MenuAction("Переобучение…", lambda: focus_card("retrainCard")),
        MenuSeparator(),
        MenuAction("Режим: Полный ↔ Лёгкий", toggle_mode),
        MenuAction("Сворачивать в трей при закрытии", toggle_minimize_to_tray),
    ]
    help_items = [
        MenuAction("О программе", about),
        MenuAction("Руководство пользователя", open_guide),
        MenuAction("Журнал приложения", open_log),
    ]
    if MenuSection is not None:  # pywebview 4.x
        menu = Menu(
            [
                MenuSection("Файл", file_items),
                MenuSection("Вид", view_items),
                MenuSection("Настройки", settings_items),
                MenuSection("Справка", help_items),
            ]
        )
    else:  # pywebview 5.x / 6.x
        menu = [
            Menu("Файл", file_items),
            Menu("Вид", view_items),
            Menu("Настройки", settings_items),
            Menu("Справка", help_items),
        ]

    start_kwargs: dict = {"menu": menu, "private_mode": False}
    icon = BASE_DIR / "assets" / "app.ico"
    if icon.exists():
        start_kwargs["icon"] = str(icon)

    try:
        webview.start(**start_kwargs)
    except Exception as exc:  # noqa: BLE001 - нет GUI/WebView2 → запасной режим
        tray.stop()
        FALLBACK_REASON = f"оконный режим недоступен: {exc}"
        backend.log(f"Оконный режим недоступен: {exc}")
        backend.log(
            "Если не хватает WebView2 Runtime, установите его: "
            "https://developer.microsoft.com/microsoft-edge/webview2/"
        )
        return False
    tray.stop()
    save_settings({"window": window_size})  # F-DSK-07: размер окна в профиль
    return True


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Десктопное приложение (отдельное окно) дашборда аномалий"
    )
    parser.add_argument("--data", default=None, help="CSV с телеметрией/результатами")
    parser.add_argument(
        "--model", default=None,
        help="ONNX-модель (по умолчанию models/default/model.onnx, F-MSV-02)",
    )
    parser.add_argument(
        "--meta", default=None,
        help="метаданные ONNX (по умолчанию рядом с выбранной моделью)",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument(
        "--no-browser", action="store_true", help="в запасном режиме не открывать браузер"
    )
    parser.add_argument(
        "--browser", action="store_true", help="сразу открыть в браузере, без окна"
    )
    args = parser.parse_args()

    init_backend(args)
    url = start_server(args.host, args.port)

    if not args.browser and run_window_mode(url):
        # Окно закрыто пользователем — завершаем процесс вместе с фоновым сервером.
        os._exit(0)
    run_browser_mode(
        url, open_browser=not args.no_browser, fallback_reason=FALLBACK_REASON
    )


if __name__ == "__main__":
    main()
