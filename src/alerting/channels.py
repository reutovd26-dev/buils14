"""Каналы доставки уведомлений об аномалиях (F-ALR-01).

Три канала: Telegram Bot API, Email (SMTP) и Generic Webhook.
Все каналы имеют единый интерфейс ``send(alert) -> ChannelResult`` и
никогда не бросают исключений при сетевых ошибках: сбой доставки — это
результат ``ok=False`` с описанием, а не падение конвейера обнаружения.
Сетевой слой построен на стандартной библиотеке (urllib), поэтому пакет
не требует дополнительных зависимостей и не зависит от PyTorch/Flask.

Формат события ``alert`` (обычный dict, готовый к JSON-сериализации)::

    {
        "service": "checkout",           # имя сервиса (F-MSV), иначе "default"
        "anomaly_type": "reconstruction",# тип аномалии (ключ cooldown, F-ALR-02)
        "timestamp": "2026-12-14T12:00:00",
        "score": 0.42, "threshold": 0.17,
        "top_features": ["cpu_percent", "latency_p95_ms"],
        "message": "свободное описание",
    }
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import smtplib
from dataclasses import dataclass
from email.message import EmailMessage
from email.utils import formatdate
from typing import Any, Mapping, Sequence
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class DeliveryError(RuntimeError):
    """Транспортная ошибка канала (сеть, DNS, таймаут)."""


def format_alert_text(alert: dict) -> str:
    """Единый человекочитаемый текст уведомления для всех каналов."""
    service = str(alert.get("service") or "default")
    atype = str(alert.get("anomaly_type") or "anomaly")
    lines = [f"[ANOMALY] {service} / {atype}"]
    if alert.get("timestamp"):
        lines.append(f"Время: {alert['timestamp']}")
    score, threshold = alert.get("score"), alert.get("threshold")
    if score is not None:
        row = f"Score: {float(score):.6g}"
        if threshold is not None:
            row += f" (порог {float(threshold):.6g})"
        lines.append(row)
    top = alert.get("top_features") or []
    if top:
        lines.append("Признаки: " + ", ".join(str(name) for name in top))
    if alert.get("message"):
        lines.append(str(alert["message"]))
    return "\n".join(lines)


@dataclass
class ChannelResult:
    """Итог попытки доставки одним каналом."""

    channel: str
    ok: bool
    detail: str = ""

    def as_dict(self) -> dict:
        return {"channel": self.channel, "ok": self.ok, "detail": self.detail}


class Channel:
    """Базовый канал. Наследники реализуют :meth:`send`."""

    name = "base"

    def send(self, alert: dict) -> ChannelResult:  # pragma: no cover - интерфейс
        raise NotImplementedError

    def _ok(self, detail: str = "") -> ChannelResult:
        return ChannelResult(self.name, True, detail)

    def _fail(self, detail: str) -> ChannelResult:
        return ChannelResult(self.name, False, detail)


def _http_post(
    url: str,
    body: bytes,
    headers: Mapping[str, str],
    timeout: float,
) -> tuple[int, bytes]:
    """POST-запрос с телом произвольного типа.

    Возвращает ``(status, body)`` даже для HTTP-ошибок 4xx/5xx; исключение
    ``DeliveryError`` возбуждается только при транспортном сбое. Вынесено
    в отдельную функцию, чтобы тесты подменяли сеть одной точкой.
    """
    request = Request(url, data=body, method="POST", headers=dict(headers))
    try:
        with urlopen(request, timeout=timeout) as response:  # noqa: S310 - URL из конфига
            return int(response.status), response.read()
    except HTTPError as exc:
        return int(exc.code), exc.read() or b""
    except (URLError, OSError, ValueError) as exc:
        raise DeliveryError(str(exc)) from exc


class TelegramChannel(Channel):
    """Отправка через Bot API ``sendMessage``."""

    name = "telegram"

    def __init__(
        self,
        bot_token: str,
        chat_id: str,
        timeout: float = 10.0,
        api_base: str = "https://api.telegram.org",
    ) -> None:
        if not bot_token or not chat_id:
            raise ValueError("Telegram: нужны bot_token и chat_id")
        self.bot_token = str(bot_token)
        self.chat_id = str(chat_id)
        self.timeout = float(timeout)
        self.api_base = api_base.rstrip("/")

    def send(self, alert: dict) -> ChannelResult:
        url = f"{self.api_base}/bot{self.bot_token}/sendMessage"
        payload = {
            "chat_id": self.chat_id,
            "text": format_alert_text(alert),
            "disable_web_page_preview": True,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        try:
            status, raw = _http_post(
                url,
                body,
                {"Content-Type": "application/json"},
                self.timeout,
            )
        except DeliveryError as exc:
            return self._fail(f"сетевая ошибка: {exc}")
        if not 200 <= status < 300:
            return self._fail(f"HTTP {status}: {raw[:200].decode('utf-8', 'replace')}")
        try:
            data = json.loads(raw.decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return self._fail("некорректный JSON в ответе Bot API")
        if not data.get("ok"):
            return self._fail(str(data.get("description", "Bot API ok=false")))
        return self._ok("sendMessage ok")


class EmailChannel(Channel):
    """Отправка письма по SMTP (STARTTLS или SMTPS на порту 465)."""

    name = "email"

    def __init__(
        self,
        host: str,
        sender: str,
        recipients: Sequence[str],
        port: int = 587,
        username: str = "",
        password: str = "",
        use_tls: bool = True,
        use_ssl: bool = False,
        timeout: float = 10.0,
    ) -> None:
        recipients = [str(addr) for addr in recipients if str(addr).strip()]
        if not host or not sender or not recipients:
            raise ValueError("Email: нужны host, sender и непустой список recipients")
        self.host = host
        self.port = int(port)
        self.sender = sender
        self.recipients = recipients
        self.username = username
        self.password = password
        self.use_tls = bool(use_tls)
        self.use_ssl = bool(use_ssl)
        self.timeout = float(timeout)

    def _message(self, alert: dict) -> EmailMessage:
        service = str(alert.get("service") or "default")
        atype = str(alert.get("anomaly_type") or "anomaly")
        msg = EmailMessage()
        msg["Subject"] = f"[Anomaly] {service} / {atype}"
        msg["From"] = self.sender
        msg["To"] = ", ".join(self.recipients)
        msg["Date"] = formatdate(localtime=True)
        msg.set_content(format_alert_text(alert))
        return msg

    def send(self, alert: dict) -> ChannelResult:
        msg = self._message(alert)
        try:
            smtp_cls = smtplib.SMTP_SSL if self.use_ssl else smtplib.SMTP
            with smtp_cls(self.host, self.port, timeout=self.timeout) as smtp:
                if self.use_tls and not self.use_ssl:
                    smtp.starttls()
                if self.username:
                    smtp.login(self.username, self.password)
                smtp.send_message(msg)
        except (smtplib.SMTPException, OSError) as exc:
            return self._fail(f"SMTP ошибка: {exc}")
        return self._ok(f"письмо отправлено: {', '.join(self.recipients)}")


class WebhookChannel(Channel):
    """Generic Webhook: POST с JSON-телом события.

    Если задан ``secret``, тело подписывается HMAC-SHA256 и подпись
    передаётся в заголовке ``X-Anomaly-Signature: sha256=<hex>``.
    """

    name = "webhook"

    def __init__(
        self,
        url: str,
        secret: str = "",
        timeout: float = 10.0,
        headers: dict[str, str] | None = None,
    ) -> None:
        if not url:
            raise ValueError("Webhook: нужен url")
        self.url = url
        self.secret = secret
        self.timeout = float(timeout)
        self.headers = dict(headers or {})

    def send(self, alert: dict) -> ChannelResult:
        body = json.dumps(
            alert, ensure_ascii=False, sort_keys=True, default=str
        ).encode("utf-8")
        headers = {"Content-Type": "application/json", **self.headers}
        if self.secret:
            digest = hmac.new(self.secret.encode("utf-8"), body, hashlib.sha256)
            headers["X-Anomaly-Signature"] = "sha256=" + digest.hexdigest()
        try:
            status, raw = _http_post(self.url, body, headers, self.timeout)
        except DeliveryError as exc:
            return self._fail(f"сетевая ошибка: {exc}")
        if not 200 <= status < 300:
            return self._fail(f"HTTP {status}: {raw[:200].decode('utf-8', 'replace')}")
        return self._ok(f"HTTP {status}")


def build_channels(config: Any) -> list[Channel]:
    """Собрать включённые каналы из конфигурации.

    Канал включён, если заполнены его обязательные поля. Пустая
    конфигурация даёт пустой список — алертинг просто выключен.
    """
    if not getattr(config, "alerting_enabled", False):
        return []
    channels: list[Channel] = []
    if config.telegram_bot_token and config.telegram_chat_id:
        channels.append(
            TelegramChannel(
                config.telegram_bot_token,
                config.telegram_chat_id,
                timeout=config.alert_http_timeout,
            )
        )
    if config.smtp_host and config.smtp_sender and config.smtp_recipients:
        channels.append(
            EmailChannel(
                host=config.smtp_host,
                port=config.smtp_port,
                sender=config.smtp_sender,
                recipients=config.smtp_recipients,
                username=config.smtp_username,
                password=config.smtp_password,
                use_tls=config.smtp_use_tls,
                use_ssl=config.smtp_use_ssl,
                timeout=config.alert_http_timeout,
            )
        )
    if config.webhook_url:
        channels.append(
            WebhookChannel(
                config.webhook_url,
                secret=config.webhook_secret,
                timeout=config.alert_http_timeout,
            )
        )
    if getattr(config, "alert_toast_enabled", False):
        # Локальный импорт: toast.py зависит от channels.py (без циклов).
        from .toast import ToastChannel

        channels.append(ToastChannel(timeout=config.alert_http_timeout))
    return channels


def _env_bool(value: str) -> bool:
    return value.strip().lower() in ("1", "true", "yes", "on")


def apply_alert_env(config: Any) -> Any:
    """Переопределить настройки алертинга переменными окружения TZ_ALERT_*.

    Секреты (токен бота, SMTP-пароль, webhook-secret) не хранятся в
    config.py, а передаются через окружение — это безопасно для репозитория
    и удобно для docker compose. Изменяет config на месте и возвращает его.
    """
    env = os.environ
    if "TZ_ALERT_ENABLED" in env:
        config.alerting_enabled = _env_bool(env["TZ_ALERT_ENABLED"])
    if "TZ_ALERT_HTTP_TIMEOUT" in env:
        config.alert_http_timeout = float(env["TZ_ALERT_HTTP_TIMEOUT"])
    if "TZ_ALERT_COOLDOWN_MIN" in env:
        config.alert_cooldown_minutes = int(env["TZ_ALERT_COOLDOWN_MIN"])
    if "TZ_ALERT_TOAST" in env:
        config.alert_toast_enabled = _env_bool(env["TZ_ALERT_TOAST"])
    mapping = {
        "TZ_ALERT_TELEGRAM_TOKEN": "telegram_bot_token",
        "TZ_ALERT_TELEGRAM_CHAT": "telegram_chat_id",
        "TZ_ALERT_SMTP_HOST": "smtp_host",
        "TZ_ALERT_SMTP_USER": "smtp_username",
        "TZ_ALERT_SMTP_PASSWORD": "smtp_password",
        "TZ_ALERT_SMTP_SENDER": "smtp_sender",
        "TZ_ALERT_WEBHOOK_URL": "webhook_url",
        "TZ_ALERT_WEBHOOK_SECRET": "webhook_secret",
    }
    for var, attr in mapping.items():
        if var in env:
            setattr(config, attr, env[var])
    if "TZ_ALERT_SMTP_PORT" in env:
        config.smtp_port = int(env["TZ_ALERT_SMTP_PORT"])
    if "TZ_ALERT_SMTP_TLS" in env:
        config.smtp_use_tls = _env_bool(env["TZ_ALERT_SMTP_TLS"])
    if "TZ_ALERT_SMTP_SSL" in env:
        config.smtp_use_ssl = _env_bool(env["TZ_ALERT_SMTP_SSL"])
    if "TZ_ALERT_SMTP_TO" in env:
        config.smtp_recipients = tuple(
            addr.strip() for addr in env["TZ_ALERT_SMTP_TO"].split(",") if addr.strip()
        )
    if "TZ_ALERT_ROUTES" in env:
        raw = json.loads(env["TZ_ALERT_ROUTES"])
        if not isinstance(raw, list):
            raise ValueError("TZ_ALERT_ROUTES должен содержать JSON-массив правил")
        config.alert_routes = tuple(raw)
    return config
