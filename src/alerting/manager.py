"""Диспетчер уведомлений: cooldown + доставка по каналам (F-ALR-02).

``AlertManager`` — единственная точка, через которую конвейер обнаружения
отправляет алерты. Он применяет cooldown-политику по паре
``(service, anomaly_type)`` и передаёт событие во все включённые каналы.
Маршрутизация по правилам добавляется в F-ALR-03, журнал и страница
настроек — в F-ALR-04.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from .channels import Channel, ChannelResult, build_channels
from .cooldown import CooldownPolicy
from .history import AlertLog
from .router import Router


@dataclass
class AlertDelivery:
    """Результат обработки одного события диспетчером."""

    alert: dict
    results: list[ChannelResult] = field(default_factory=list)
    suppressed: bool = False
    reason: str = ""

    @property
    def ok(self) -> bool:
        return bool(self.results) and all(r.ok for r in self.results)

    @property
    def status(self) -> str:
        """Статус доставки для журнала (F-ALR-04)."""
        if self.suppressed:
            return "suppressed"
        if self.reason == "каналы не настроены":
            return "no_channels"
        if self.reason == "нет маршрута":
            return "no_route"
        if not self.results:
            return "error"
        successes = sum(1 for result in self.results if result.ok)
        if successes == len(self.results):
            return "sent"
        return "partial" if successes else "error"

    def as_dict(self) -> dict:
        return {
            "alert": self.alert,
            "results": [r.as_dict() for r in self.results],
            "suppressed": self.suppressed,
            "reason": self.reason,
            "ok": self.ok,
        }


class AlertManager:
    """Применяет cooldown и отправляет алерт во включённые каналы."""

    def __init__(
        self,
        config,
        channels: list[Channel] | None = None,
        cooldown: CooldownPolicy | None = None,
        router: Router | None = None,
        log: AlertLog | None = None,
        clock=time.monotonic,
    ) -> None:
        self.config = config
        self.channels = list(channels) if channels is not None else build_channels(config)
        self.cooldown = cooldown or CooldownPolicy.from_config(config)
        self.router = router or Router.from_config(config)
        self.log = log
        self.clock = clock
        self.counters: dict[str, int] = {"total": 0}

    def dispatch(self, alert: dict, force: bool = False) -> AlertDelivery:
        """Обработать событие: cooldown → доставка → журнал.

        Подавленный алерт не отправляется и не занимает cooldown-слот
        заново. Если каналы не настроены, событие тоже не отправляется,
        но и не блокирует будущие уведомления. ``force=True`` обходит
        cooldown — используется кнопкой «Тестовый алерт» (F-ALR-04).
        """
        service = alert.get("service")
        anomaly_type = alert.get("anomaly_type")
        if not self.channels:
            delivery = AlertDelivery(alert, [], False, "каналы не настроены")
        else:
            targets = self.router.select(alert, self.channels)
            if not targets:
                delivery = AlertDelivery(alert, [], False, "нет маршрута")
            elif not force and not self.cooldown.allow(
                service, anomaly_type, now=self.clock()
            ):
                delivery = AlertDelivery(alert, [], True, "cooldown")
            else:
                results = [channel.send(alert) for channel in targets]
                delivery = AlertDelivery(alert, results, False, "")
        self.counters["total"] = self.counters.get("total", 0) + 1
        self.counters[delivery.status] = self.counters.get(delivery.status, 0) + 1
        if self.log is not None:
            self.log.record(delivery)
        return delivery

    def snapshot(self) -> dict:
        """Состояние диспетчера для страницы алертов (F-ALR-04)."""
        return {
            "enabled": bool(getattr(self.config, "alerting_enabled", False)),
            "channels": [channel.name for channel in self.channels],
            "routes": self.router.describe(),
            "cooldown": self.cooldown.snapshot(now=self.clock()),
            "counters": dict(self.counters),
        }
