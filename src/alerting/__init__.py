"""Система алертинга (F-ALR): каналы, cooldown, маршрутизация, журнал, toast."""
from .channels import (
    Channel,
    ChannelResult,
    DeliveryError,
    EmailChannel,
    TelegramChannel,
    WebhookChannel,
    apply_alert_env,
    build_channels,
    format_alert_text,
)
from .cooldown import CooldownPolicy, alert_key
from .history import AlertLog
from .manager import AlertDelivery, AlertManager
from .router import AlertRoute, Router
from .toast import ToastChannel, toast_backend

__all__ = [
    "Channel",
    "ChannelResult",
    "DeliveryError",
    "EmailChannel",
    "TelegramChannel",
    "WebhookChannel",
    "apply_alert_env",
    "build_channels",
    "format_alert_text",
    "CooldownPolicy",
    "alert_key",
    "AlertDelivery",
    "AlertManager",
    "AlertLog",
    "AlertRoute",
    "Router",
    "ToastChannel",
    "toast_backend",
]
