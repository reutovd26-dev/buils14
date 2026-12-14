"""Нативные OS-уведомления (Toast) как канал алертинга (F-ALR-05).

Кроссплатформенный канал без сторонних зависимостей:

* **Windows 10/11** — системный Toast через WinRT
  ``Windows.UI.Notifications`` из PowerShell (входит в состав ОС);
* **Linux** — ``notify-send`` (пакет libnotify-bin, стандарт для
  Ubuntu 22.04+ с рабочим столом);
* **macOS** — ``osascript`` (Notification Center).

Как и все каналы (F-ALR-01), ``send`` никогда не бросает исключений:
отсутствие механизма уведомлений, таймаут или ошибка процесса дают
``ChannelResult(ok=False, detail=...)``, а не падение конвейера детекции.
В headless-окружении (CI, сервер без GUI) канал просто сообщает, что
уведомление показать нельзя.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from typing import Callable
from xml.sax.saxutils import escape as xml_escape

from .channels import Channel, ChannelResult, format_alert_text

APP_NAME = "Anomaly Detection"
WINDOWS_APP_ID = "AnomalyDetection.Telemetry"


def toast_backend(platform: str | None = None) -> str | None:
    """Имя механизма уведомлений для платформы: windows / linux / macos.

    ``None`` — платформа не поддерживается. Параметр ``platform``
    позволяет подменить определение ОС в тестах.
    """
    plat = sys.platform if platform is None else platform
    if plat.startswith("win"):
        return "windows"
    if plat.startswith("linux"):
        return "linux"
    if plat == "darwin":
        return "macos"
    return None


def _default_runner(argv: list[str], timeout: float) -> subprocess.CompletedProcess:
    kwargs: dict = {}
    if os.name == "nt":  # не показывать консоль PowerShell из оконного .exe
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    return subprocess.run(
        argv, capture_output=True, text=True, timeout=timeout, check=False, **kwargs
    )


def _windows_script(title: str, body: str) -> str:
    """PowerShell-скрипт показа Toast через WinRT (Windows 10/11)."""
    xml = (
        '<toast activation="foreground"><visual><binding template="ToastGeneric">'
        f"<text>{xml_escape(title)}</text>"
        f"<text>{xml_escape(body)}</text>"
        "</binding></visual>"
        '<audio src="ms-winsoundevent:Notification.Default"/></toast>'
    )
    # одинарные кавычки внутри PowerShell-строки удваиваются
    xml_ps = xml.replace("'", "''")
    return (
        "[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, "
        "ContentType = WindowsRuntime] | Out-Null; "
        "[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom, "
        "ContentType = WindowsRuntime] | Out-Null; "
        "$xml = New-Object Windows.Data.Xml.Dom.XmlDocument; "
        f"$xml.LoadXml('{xml_ps}'); "
        "$toast = [Windows.UI.Notifications.ToastNotification]::new($xml); "
        "[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier("
        f"'{WINDOWS_APP_ID}').Show($toast)"
    )


def _applescript_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


class ToastChannel(Channel):
    """Нативное уведомление ОС о событии аномалии.

    ``runner`` и ``platform`` внедряются для тестов; в проде используются
    ``subprocess.run`` и реальная ОС. ``timeout`` ограничивает время
    ожидания процесса уведомления.
    """

    name = "toast"

    def __init__(
        self,
        timeout: float = 5.0,
        runner: Callable[[list[str], float], subprocess.CompletedProcess] | None = None,
        platform: str | None = None,
    ) -> None:
        self.timeout = float(timeout)
        self.runner = runner or _default_runner
        self.platform = platform

    # ------------------------------------------------------------------ сборка

    def _title_body(self, alert: dict) -> tuple[str, str]:
        service = str(alert.get("service") or "default")
        atype = str(alert.get("anomaly_type") or "anomaly")
        title = f"Аномалия: {service} / {atype}"
        body = format_alert_text(alert)
        return title, body

    def _argv(self, backend: str, title: str, body: str) -> list[str] | None:
        if backend == "windows":
            return [
                "powershell.exe",
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                _windows_script(title, body),
            ]
        if backend == "linux":
            return [
                "notify-send",
                "-a",
                APP_NAME,
                "-u",
                "normal",
                "-t",
                "8000",
                title,
                body,
            ]
        if backend == "macos":
            flat = body.replace("\n", " · ")
            script = (
                f'display notification "{_applescript_escape(flat)}" '
                f'with title "{_applescript_escape(title)}"'
            )
            return ["osascript", "-e", script]
        return None

    # ------------------------------------------------------------------ отправка

    def send(self, alert: dict) -> ChannelResult:
        return self.show(*self._title_body(alert))

    def show(self, title: str, body: str) -> ChannelResult:
        """Произвольное OS-уведомление (не только алерт): заголовок + текст.

        F-DSK-08: используется и для сервисных сообщений десктопа
        (например, fallback на браузер). Как и ``send``, не бросает
        исключений — отсутствие механизма уведомлений даёт ok=False.
        """
        backend = toast_backend(self.platform)
        if backend is None:
            return self._fail(f"платформа не поддерживает toast: {sys.platform}")
        argv = self._argv(backend, title, body)
        if argv is None:  # pragma: no cover - защита от рассинхрона backend/argv
            return self._fail(f"нет сценария уведомления для {backend}")
        if shutil.which(argv[0]) is None:
            hint = {
                "windows": "PowerShell не найден в PATH",
                "linux": "notify-send не найден (установите libnotify-bin)",
                "macos": "osascript не найден",
            }[backend]
            return self._fail(hint)
        try:
            completed = self.runner(argv, self.timeout)
        except subprocess.TimeoutExpired:
            return self._fail(f"таймаут {self.timeout:g} с при показе уведомления")
        except (OSError, subprocess.SubprocessError) as exc:
            return self._fail(f"не удалось показать уведомление: {exc}")
        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout or "").strip()
            return self._fail(f"{argv[0]} вернул {completed.returncode}: {detail[:200]}")
        return self._ok(f"{backend} toast показан")
