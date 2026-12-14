"""Тесты каналов доставки уведомлений (F-ALR-01): Telegram, Email, Webhook."""
from __future__ import annotations

import hashlib
import hmac
import json
import smtplib

import pytest

from config import Config
from src.alerting import (
    ChannelResult,
    DeliveryError,
    EmailChannel,
    TelegramChannel,
    WebhookChannel,
    apply_alert_env,
    build_channels,
    format_alert_text,
)
from src.alerting import channels as ch

ALERT = {
    "service": "checkout",
    "anomaly_type": "reconstruction",
    "timestamp": "2026-12-14T12:00:00",
    "score": 0.42,
    "threshold": 0.17,
    "top_features": ["cpu_percent", "latency_p95_ms"],
    "message": "всплеск ошибок реконструкции",
}


# ---------- формат текста ----------

def test_format_alert_text_contains_key_fields() -> None:
    text = format_alert_text(ALERT)
    assert "checkout" in text and "reconstruction" in text
    assert "0.42" in text and "0.17" in text
    assert "cpu_percent" in text and "всплеск" in text


def test_format_alert_text_defaults() -> None:
    text = format_alert_text({})
    assert "default" in text and "anomaly" in text


# ---------- Telegram ----------

def test_telegram_send_success(monkeypatch) -> None:
    calls = {}

    def fake_post(url, body, headers, timeout):
        calls.update(url=url, payload=json.loads(body), timeout=timeout,
                     headers=headers)
        return 200, json.dumps({"ok": True}).encode()

    monkeypatch.setattr(ch, "_http_post", fake_post)
    channel = TelegramChannel("123:ABC", "42", timeout=5)
    result = channel.send(ALERT)
    assert isinstance(result, ChannelResult) and result.ok
    assert calls["url"] == "https://api.telegram.org/bot123:ABC/sendMessage"
    assert calls["payload"]["chat_id"] == "42"
    assert "checkout" in calls["payload"]["text"]
    assert calls["timeout"] == 5


def test_telegram_api_error(monkeypatch) -> None:
    monkeypatch.setattr(
        ch, "_http_post",
        lambda *a, **k: (200, json.dumps(
            {"ok": False, "description": "chat not found"}).encode()),
    )
    result = TelegramChannel("t", "c").send(ALERT)
    assert not result.ok and "chat not found" in result.detail


def test_telegram_http_error(monkeypatch) -> None:
    monkeypatch.setattr(ch, "_http_post", lambda *a, **k: (500, b"boom"))
    result = TelegramChannel("t", "c").send(ALERT)
    assert not result.ok and "500" in result.detail


def test_telegram_network_error_does_not_raise(monkeypatch) -> None:
    def boom(*a, **k):
        raise DeliveryError("offline")

    monkeypatch.setattr(ch, "_http_post", boom)
    result = TelegramChannel("t", "c").send(ALERT)
    assert not result.ok and "offline" in result.detail


def test_telegram_bad_json(monkeypatch) -> None:
    monkeypatch.setattr(ch, "_http_post", lambda *a, **k: (200, b"<html>"))
    result = TelegramChannel("t", "c").send(ALERT)
    assert not result.ok and "JSON" in result.detail


def test_telegram_requires_credentials() -> None:
    with pytest.raises(ValueError):
        TelegramChannel("", "chat")


# ---------- Webhook ----------

def test_webhook_posts_json_with_signature(monkeypatch) -> None:
    calls = {}

    def fake_post(url, body, headers, timeout):
        calls.update(url=url, body=body, headers=headers)
        return 204, b""

    monkeypatch.setattr(ch, "_http_post", fake_post)
    result = WebhookChannel("https://hook.example/x", secret="s3cret").send(ALERT)
    assert result.ok
    assert json.loads(calls["body"].decode("utf-8")) == ALERT
    expected = hmac.new(b"s3cret", calls["body"], hashlib.sha256).hexdigest()
    assert calls["headers"]["X-Anomaly-Signature"] == "sha256=" + expected
    assert calls["headers"]["Content-Type"] == "application/json"


def test_webhook_without_secret_has_no_signature(monkeypatch) -> None:
    calls = {}
    monkeypatch.setattr(
        ch, "_http_post",
        lambda url, body, headers, timeout: (
            calls.update(headers=headers) or (200, b"")
        ),
    )
    assert WebhookChannel("https://hook.example/x").send(ALERT).ok
    assert "X-Anomaly-Signature" not in calls["headers"]


def test_webhook_http_error(monkeypatch) -> None:
    monkeypatch.setattr(ch, "_http_post", lambda *a, **k: (403, b"denied"))
    result = WebhookChannel("https://hook.example/x").send(ALERT)
    assert not result.ok and "403" in result.detail


def test_webhook_network_error_does_not_raise(monkeypatch) -> None:
    def boom(*a, **k):
        raise DeliveryError("too slow")

    monkeypatch.setattr(ch, "_http_post", boom)
    result = WebhookChannel("https://hook.example/x").send(ALERT)
    assert not result.ok and "too slow" in result.detail


def test_webhook_requires_url() -> None:
    with pytest.raises(ValueError):
        WebhookChannel("")


# ---------- Email ----------

class FakeSMTP:
    instances: list["FakeSMTP"] = []
    fail_send = False

    def __init__(self, host, port, timeout=None):
        self.host, self.port, self.timeout = host, port, timeout
        self.calls: list[str] = []
        self.message = None
        FakeSMTP.instances.append(self)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.calls.append("quit")
        return False

    def starttls(self):
        self.calls.append("starttls")

    def login(self, user, password):
        self.calls.append(f"login:{user}:{password}")

    def send_message(self, msg):
        if FakeSMTP.fail_send:
            raise smtplib.SMTPException("relay denied")
        self.message = msg
        self.calls.append("send")


@pytest.fixture()
def fake_smtp(monkeypatch):
    FakeSMTP.instances = []
    FakeSMTP.fail_send = False
    monkeypatch.setattr(ch.smtplib, "SMTP", FakeSMTP)
    monkeypatch.setattr(ch.smtplib, "SMTP_SSL", FakeSMTP)
    return FakeSMTP


def test_email_send_starttls_and_login(fake_smtp) -> None:
    channel = EmailChannel(
        "smtp.example.org", "alerts@example.org",
        ["oncall@example.org", "sre@example.org"],
        username="bot", password="pw",
    )
    result = channel.send(ALERT)
    assert result.ok
    smtp = fake_smtp.instances[-1]
    assert smtp.calls == ["starttls", "login:bot:pw", "send", "quit"]
    assert smtp.message["Subject"] == "[Anomaly] checkout / reconstruction"
    assert smtp.message["To"] == "oncall@example.org, sre@example.org"
    assert "0.42" in smtp.message.get_content()


def test_email_ssl_skips_starttls(fake_smtp, monkeypatch) -> None:
    used = {}

    class SSLFake(FakeSMTP):
        def __init__(self, *a, **k):
            used["ssl"] = True
            super().__init__(*a, **k)

    monkeypatch.setattr(ch.smtplib, "SMTP_SSL", SSLFake)
    channel = EmailChannel(
        "smtp.example.org", "a@example.org", ["b@example.org"],
        port=465, use_ssl=True, use_tls=True,
    )
    assert channel.send(ALERT).ok
    assert used.get("ssl") is True
    assert "starttls" not in fake_smtp.instances[-1].calls


def test_email_failure_returns_result(fake_smtp) -> None:
    fake_smtp.fail_send = True
    channel = EmailChannel("smtp.example.org", "a@example.org", ["b@example.org"])
    result = channel.send(ALERT)
    assert not result.ok and "relay denied" in result.detail


def test_email_requires_recipients() -> None:
    with pytest.raises(ValueError):
        EmailChannel("smtp.example.org", "a@example.org", [])


# ---------- сборка каналов из конфигурации ----------

def _full_config() -> Config:
    cfg = Config()
    cfg.alerting_enabled = True
    cfg.telegram_bot_token = "123:ABC"
    cfg.telegram_chat_id = "42"
    cfg.smtp_host = "smtp.example.org"
    cfg.smtp_sender = "a@example.org"
    cfg.smtp_recipients = ("b@example.org",)
    cfg.webhook_url = "https://hook.example/x"
    return cfg


def test_build_channels_disabled_by_default() -> None:
    assert build_channels(Config()) == []


def test_build_channels_enabled_but_empty() -> None:
    cfg = Config()
    cfg.alerting_enabled = True
    assert build_channels(cfg) == []


def test_build_channels_full() -> None:
    channels = build_channels(_full_config())
    assert [c.name for c in channels] == ["telegram", "email", "webhook"]


def test_build_channels_partial() -> None:
    cfg = Config()
    cfg.alerting_enabled = True
    cfg.webhook_url = "https://hook.example/x"
    channels = build_channels(cfg)
    assert [c.name for c in channels] == ["webhook"]


# ---------- ENV-переопределения ----------

def test_apply_alert_env(monkeypatch) -> None:
    monkeypatch.setenv("TZ_ALERT_ENABLED", "1")
    monkeypatch.setenv("TZ_ALERT_TELEGRAM_TOKEN", "tok")
    monkeypatch.setenv("TZ_ALERT_TELEGRAM_CHAT", "777")
    monkeypatch.setenv("TZ_ALERT_SMTP_TO", "a@x.io, b@x.io")
    monkeypatch.setenv("TZ_ALERT_SMTP_PORT", "465")
    monkeypatch.setenv("TZ_ALERT_SMTP_SSL", "true")
    monkeypatch.setenv("TZ_ALERT_WEBHOOK_URL", "https://hook.example/y")
    cfg = apply_alert_env(Config())
    assert cfg.alerting_enabled is True
    assert cfg.telegram_bot_token == "tok" and cfg.telegram_chat_id == "777"
    assert cfg.smtp_recipients == ("a@x.io", "b@x.io")
    assert cfg.smtp_port == 465 and cfg.smtp_use_ssl is True
    assert cfg.webhook_url == "https://hook.example/y"


def test_apply_alert_env_noop_without_vars(monkeypatch) -> None:
    import os
    for var in list(os.environ):
        if var.startswith("TZ_ALERT_"):
            monkeypatch.delenv(var)
    cfg = apply_alert_env(Config())
    assert cfg.alerting_enabled is False and cfg.telegram_bot_token == ""
