"""Маршрутизация алертов по правилам из config.py (F-ALR-03).

Правило — обычный словарь (или :class:`AlertRoute`)::

    {
        "services": ["checkout", "payments"],   # пусто = любые сервисы
        "anomaly_types": ["latency_spike"],     # пусто = любые типы
        "channels": ["telegram", "webhook"],    # пусто = все каналы
        "enabled": True,
    }

Правила задаются в ``Config.alert_routes`` (кортеж словарей) или через
ENV ``TZ_ALERT_ROUTES`` (JSON-массив). Если правил нет, алерт уходит во
все включённые каналы. Если правила есть, но ни одно не подошло, также
действует маршрут по умолчанию — все каналы: правило не должно молча
«терять» аварии. Правило лишь сужает список каналов для подходящих под
фильтры событий.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .channels import Channel

KNOWN_CHANNELS = ("telegram", "email", "webhook", "toast")


def _as_tuple(values: Iterable[str] | None) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, str):
        values = [values]
    return tuple(str(value).strip() for value in values if str(value).strip())


@dataclass(frozen=True)
class AlertRoute:
    """Одно правило маршрутизации."""

    services: tuple[str, ...] = ()
    anomaly_types: tuple[str, ...] = ()
    channels: tuple[str, ...] = ()
    enabled: bool = True

    @classmethod
    def from_dict(cls, data: dict) -> "AlertRoute":
        if not isinstance(data, dict):
            raise ValueError(f"Правило маршрутизации должно быть объектом: {data!r}")
        return cls(
            services=_as_tuple(data.get("services")),
            anomaly_types=_as_tuple(data.get("anomaly_types")),
            channels=_as_tuple(data.get("channels")),
            enabled=bool(data.get("enabled", True)),
        )

    def matches(self, alert: dict) -> bool:
        if not self.enabled:
            return False
        service = str(alert.get("service") or "default")
        anomaly_type = str(alert.get("anomaly_type") or "anomaly")
        if self.services and service not in self.services:
            return False
        if self.anomaly_types and anomaly_type not in self.anomaly_types:
            return False
        return True

    def to_dict(self) -> dict:
        return {
            "services": list(self.services),
            "anomaly_types": list(self.anomaly_types),
            "channels": list(self.channels),
            "enabled": self.enabled,
        }


@dataclass
class Router:
    """Набор правил; выбирает каналы для конкретного алерта."""

    routes: tuple[AlertRoute, ...] = field(default_factory=tuple)

    @classmethod
    def from_config(cls, config) -> "Router":
        raw = getattr(config, "alert_routes", ()) or ()
        return cls(routes=tuple(AlertRoute.from_dict(item) for item in raw))

    @classmethod
    def from_list(cls, items: Sequence[dict]) -> "Router":
        return cls(routes=tuple(AlertRoute.from_dict(item) for item in items))

    def select(self, alert: dict, channels: list[Channel]) -> list[Channel]:
        """Каналы, которым нужно доставить алерт.

        * правил нет → все каналы;
        * ни одно правило не подошло → все каналы (маршрут по умолчанию);
        * иначе — объединение каналов из подошедших правил; пустой список
          каналов в правиле означает «все каналы».
        """
        if not self.routes:
            return list(channels)
        matched = [route for route in self.routes if route.matches(alert)]
        if not matched:
            return list(channels)
        names: list[str] = []
        for route in matched:
            route_names = route.channels or tuple(c.name for c in channels)
            for name in route_names:
                if name not in names:
                    names.append(name)
        return [channel for channel in channels if channel.name in names]

    def describe(self) -> list[dict]:
        return [route.to_dict() for route in self.routes]
