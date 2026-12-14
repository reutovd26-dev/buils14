"""NF-09: кроссплатформенность десктопа (Windows 10/11 + Linux Ubuntu 22.04+).

Живое тестирование Linux выполняется в этом окружении (полный pytest +
смоук бандла/AppImage); Windows и Ubuntu 22.04 — CI-матрицей
.github/workflows/desktop.yml (запускается при push в GitHub). Здесь:
симуляция платформ для ОС-зависимого кода, статические проверки
переносимости и согласованности скриптов/CI.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

import desktop_window as dw
from src.alerting import toast as toast_mod
from src.alerting.toast import ToastChannel, toast_backend

ROOT = Path(__file__).resolve().parent.parent


# ---------- ОС-зависимые механизмы: матрица платформ ----------


@pytest.mark.parametrize(
    "platform,backend",
    [("win32", "windows"), ("linux", "linux"), ("darwin", "macos"), ("freebsd13", None)],
)
def test_toast_backend_matrix(platform, backend) -> None:
    assert toast_backend(platform) == backend


def test_windows_toast_uses_powershell(monkeypatch) -> None:
    monkeypatch.setattr(toast_mod.shutil, "which", lambda name: f"C:\\\\{name}.exe")
    calls: list[list[str]] = []

    def runner(argv, timeout):
        calls.append(argv)
        return subprocess.CompletedProcess(argv, 0, "", "")

    result = ToastChannel(runner=runner, platform="win32").send(
        {"service": "orders", "anomaly_type": "spike", "score": 1.5, "threshold": 0.5}
    )
    assert result.ok
    assert any("powershell" in arg.lower() for arg in calls[0])


def test_windows_runner_hides_console(monkeypatch) -> None:
    """В оконном .exe PowerShell не должен показывать консоль (CREATE_NO_WINDOW)."""
    captured: dict = {}

    def fake_run(argv, **kwargs):
        captured.update(kwargs)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(toast_mod.os, "name", "nt")
    monkeypatch.setattr(toast_mod.subprocess, "run", fake_run)
    monkeypatch.setattr(
        toast_mod.subprocess, "CREATE_NO_WINDOW", 0x08000000, raising=False
    )
    toast_mod._default_runner(["powershell", "-Command", "x"], timeout=1.0)
    assert captured.get("creationflags") == 0x08000000


def test_linux_runner_no_creationflags(monkeypatch) -> None:
    captured: dict = {}

    def fake_run(argv, **kwargs):
        captured.update(kwargs)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(toast_mod.os, "name", "posix")
    monkeypatch.setattr(toast_mod.subprocess, "run", fake_run)
    toast_mod._default_runner(["notify-send", "a", "b"], timeout=1.0)
    assert "creationflags" not in captured


# ---------- трей: одинаковое graceful-поведение на всех ОС ----------


@pytest.mark.parametrize("platform", ["win32", "linux", "darwin"])
def test_tray_graceful_without_pystray_all_platforms(monkeypatch, platform) -> None:
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setitem(sys.modules, "pystray", None)
    tray = dw.TrayController(object())
    assert tray.start() is False
    assert tray.on_closing() is True  # закрытие окна завершает приложение


def test_tray_disabled_by_env(monkeypatch) -> None:
    """TZ_TRAY=0 — headless CI/серверы: трей не создаётся даже с pystray."""
    monkeypatch.setenv("TZ_TRAY", "0")
    lines: list[str] = []
    monkeypatch.setattr(dw.backend, "log", lambda msg: lines.append(msg))
    tray = dw.TrayController(object())
    assert tray.start() is False
    assert any("TZ_TRAY=0" in line for line in lines)


# ---------- статическая переносимость кода ----------


def test_no_posix_only_imports() -> None:
    """Десктоп-код не использует POSIX-only модули (Windows совместимость)."""
    forbidden = ("import fcntl", "import pwd", "import grp", "import termios", "os.fork(")
    targets = [
        ROOT / "desktop_app.py",
        ROOT / "desktop_window.py",
        ROOT / "config.py",
        *sorted((ROOT / "src").rglob("*.py")),
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"{path.name}: POSIX-only {token}"


def test_no_python311_only_syntax() -> None:
    """Ubuntu 22.04 = Python 3.10: код не использует 3.11+ возможности."""
    forbidden = ("import tomllib", "datetime.UTC", "except*", "from typing import Self")
    targets = [
        ROOT / "desktop_app.py",
        ROOT / "desktop_window.py",
        *sorted((ROOT / "src").rglob("*.py")),
    ]
    for path in targets:
        text = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in text, f"{path.name}: 3.11+ {token}"


# ---------- Windows-скрипты запуска ----------


def test_bat_scripts_consistent() -> None:
    bats = {p.name: p.read_text(encoding="utf-8") for p in ROOT.glob("*.bat")}
    for name in ("install.bat", "install_full.bat", "start.bat", "train_and_start.bat", "build_desktop.bat"):
        assert name in bats, f"нет {name}"
        assert "chcp 65001" in bats[name]  # кириллица в консоли Windows
    assert "desktop_window.py" in bats["start.bat"]
    assert "requirements-desktop.txt" in bats["install.bat"]
    assert "requirements.txt" in bats["install_full.bat"]
    assert "run_all.py" in bats["train_and_start.bat"]
    assert "build_desktop.py" in bats["build_desktop.bat"]


# ---------- CI-матрица Windows + Ubuntu 22.04 ----------


def test_ci_desktop_workflow_matrix() -> None:
    workflow = (ROOT / ".github" / "workflows" / "desktop.yml").read_text(encoding="utf-8")
    assert "windows-latest" in workflow
    assert "ubuntu-22.04" in workflow
    assert "python -m pytest" in workflow
    assert "build_desktop.py --smoke" in workflow
    assert "make_appimage.sh" in workflow
    assert 'TZ_TRAY: "0"' in workflow
    assert '"3.10"' in workflow  # системный Python Ubuntu 22.04


# ---------- отчёт о живом тестировании платформ ----------


def test_crossplatform_report_exists() -> None:
    report = ROOT / "docs" / "Тестирование_платформ.md"
    assert report.exists()
    text = report.read_text(encoding="utf-8")
    assert "Windows" in text and "Ubuntu 22.04" in text
    assert "desktop.yml" in text
