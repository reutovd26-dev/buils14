"""Тесты нативных OS-уведомлений (Toast) как канала алертинга (F-ALR-05).

Все проверки идут с подменённым runner'ом процесса и платформой, поэтому
тесты не требуют GUI и работают в headless-окружении (CI).
"""
from __future__ import annotations

import subprocess

import pytest

from config import Config
from src.alerting import (
    AlertLog,
    AlertManager,
    CooldownPolicy,
    Router,
    ToastChannel,
    apply_alert_env,
    build_channels,
    toast_backend,
)
from src.alerting import toast as toast_mod


class FakeRunner:
    """Запоминает argv и возвращает заданный результат процесса."""

    def __init__(self, returncode: int = 0, stderr: str = "", raises: Exception | None = None):
        self.calls: list[tuple[list[str], float]] = []
        self.returncode = returncode
        self.stderr = stderr
        self.raises = raises

    def __call__(self, argv: list[str], timeout: float) -> subprocess.CompletedProcess:
        self.calls.append((list(argv), timeout))
        if self.raises is not None:
            raise self.raises
        return subprocess.CompletedProcess(argv, self.returncode, "", self.stderr)


@pytest.fixture(autouse=True)
def fake_which(monkeypatch):
    """Считаем все бинарники доступными (тесты не зависят от ОС)."""
    monkeypatch.setattr(toast_mod.shutil, "which", lambda name: f"/usr/bin/{name}")


def _alert(**overrides) -> dict:
    alert = {
        "service": "checkout",
        "anomaly_type": "reconstruction",
        "timestamp": "2026-12-14T12:00:00",
        "score": 0.42,
        "threshold": 0.17,
        "top_features": ["cpu_percent"],
    }
    alert.update(overrides)
    return alert


# ---------- определение платформы ----------


def test_toast_backend_mapping() -> None:
    assert toast_backend("win32") == "windows"
    assert toast_backend("linux") == "linux"
    assert toast_backend("darwin") == "macos"
    assert toast_backend("sunos5") is None


# ---------- Windows ----------


def test_windows_toast_argv_and_script() -> None:
    runner = FakeRunner()
    channel = ToastChannel(runner=runner, platform="win32", timeout=7.0)
    result = channel.send(_alert())
    assert result.ok and result.channel == "toast"
    argv, timeout = runner.calls[0]
    assert timeout == 7.0
    assert argv[0] == "powershell.exe"
    assert "-NoProfile" in argv and "-NonInteractive" in argv
    script = argv[-1]
    assert "ToastNotificationManager" in script
    assert "LoadXml" in script
    assert "checkout / reconstruction" in script
    assert "ToastGeneric" in script


def test_windows_xml_and_powershell_escaping() -> None:
    runner = FakeRunner()
    channel = ToastChannel(runner=runner, platform="win32")
    channel.send(_alert(service="a&b<c>", message="it's a \"test\""))
    script = runner.calls[0][0][-1]
    assert "a&amp;b&lt;c&gt;" in script      # XML-экранирование
    assert "''" in script                    # удвоение кавычек PowerShell
    assert "<text>" in script


# ---------- Linux ----------


def test_linux_notify_send_argv() -> None:
    runner = FakeRunner()
    channel = ToastChannel(runner=runner, platform="linux")
    result = channel.send(_alert())
    assert result.ok
    argv, _ = runner.calls[0]
    assert argv[0] == "notify-send"
    assert "-a" in argv and "Anomaly Detection" in argv
    title, body = argv[-2], argv[-1]
    assert "checkout / reconstruction" in title
    assert "0.42" in body and "cpu_percent" in body


def test_linux_missing_notify_send(monkeypatch) -> None:
    monkeypatch.setattr(toast_mod.shutil, "which", lambda name: None)
    runner = FakeRunner()
    result = ToastChannel(runner=runner, platform="linux").send(_alert())
    assert not result.ok
    assert "libnotify-bin" in result.detail
    assert runner.calls == []


# ---------- macOS ----------


def test_macos_osascript_argv_and_escaping() -> None:
    runner = FakeRunner()
    channel = ToastChannel(runner=runner, platform="darwin")
    result = channel.send(_alert(message='say "hi" \\ now'))
    assert result.ok
    argv, _ = runner.calls[0]
    assert argv[0] == "osascript" and argv[1] == "-e"
    script = argv[2]
    assert script.startswith("display notification")
    assert '\\"hi\\"' in script
    assert "\\\\" in script
    assert "\n" not in script  # многострочный текст свёрнут в одну строку


# ---------- отказы ----------


def test_unsupported_platform() -> None:
    runner = FakeRunner()
    result = ToastChannel(runner=runner, platform="freebsd14").send(_alert())
    assert not result.ok
    assert "не поддерживает" in result.detail
    assert runner.calls == []


def test_runner_oserror_is_caught() -> None:
    runner = FakeRunner(raises=OSError("нет процесса"))
    result = ToastChannel(runner=runner, platform="linux").send(_alert())
    assert not result.ok
    assert "не удалось показать" in result.detail


def test_runner_timeout_is_caught() -> None:
    runner = FakeRunner(raises=subprocess.TimeoutExpired(cmd="notify-send", timeout=5))
    result = ToastChannel(runner=runner, platform="linux").send(_alert())
    assert not result.ok
    assert "таймаут" in result.detail


def test_nonzero_returncode() -> None:
    runner = FakeRunner(returncode=1, stderr="нет дисплея")
    result = ToastChannel(runner=runner, platform="linux").send(_alert())
    assert not result.ok
    assert "вернул 1" in result.detail
    assert "нет дисплея" in result.detail


# ---------- интеграция с конфигурацией и диспетчером ----------


def test_build_channels_includes_toast() -> None:
    cfg = Config()
    cfg.alerting_enabled = True
    assert "toast" not in [c.name for c in build_channels(cfg)]
    cfg.alert_toast_enabled = True
    channels = build_channels(cfg)
    assert [c.name for c in channels] == ["toast"]
    assert isinstance(channels[0], ToastChannel)


def test_apply_alert_env_toast(monkeypatch) -> None:
    cfg = Config()
    monkeypatch.setenv("TZ_ALERT_TOAST", "1")
    apply_alert_env(cfg)
    assert cfg.alert_toast_enabled is True
    monkeypatch.setenv("TZ_ALERT_TOAST", "0")
    apply_alert_env(cfg)
    assert cfg.alert_toast_enabled is False


def test_router_can_route_to_toast_only() -> None:
    cfg = Config()
    cfg.alerting_enabled = True
    cfg.alert_toast_enabled = True
    cfg.webhook_url = "http://example.invalid/hook"
    cfg.alert_routes = ({"services": ["checkout"], "channels": ["toast"]},)
    channels = build_channels(cfg)
    router = Router.from_config(cfg)
    targets = router.select(_alert(), channels)
    assert [c.name for c in targets] == ["toast"]
    # другой сервис → маршрут по умолчанию (все каналы)
    targets = router.select(_alert(service="payments"), channels)
    assert {c.name for c in targets} == {"toast", "webhook"}


def test_manager_logs_toast_delivery(tmp_path) -> None:
    runner = FakeRunner()
    cfg = Config()
    cfg.alerting_enabled = True
    log = AlertLog(tmp_path / "alerts.jsonl")
    manager = AlertManager(
        cfg,
        channels=[ToastChannel(runner=runner, platform="linux")],
        cooldown=CooldownPolicy(ttl_seconds=0.0),
        log=log,
    )
    delivery = manager.dispatch(_alert())
    assert delivery.status == "sent"
    assert len(runner.calls) == 1
    entry = log.entries()[0]
    assert entry["results"][0]["channel"] == "toast"
    assert entry["results"][0]["ok"] is True
