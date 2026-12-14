"""Cooldown-политика алертинга (F-ALR-02).

Подавляет повторные уведомления по одной и той же паре
``(service, anomaly_type)``: после успешной отправки следующий алерт с
таким же ключом пропускается, пока не истечёт окно ``ttl``.

Время берётся из монотонических часов (``time.monotonic``), поэтому
перевод системного времени не влияет на подавление. Политика не зависит
от каналов доставки и легко тестируется с подменой часов.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field


def alert_key(service: str | None, anomaly_type: str | None) -> tuple[str, str]:
    """Нормализованный ключ подавления: пустые значения → default/anomaly."""
    return (
        str(service or "default").strip() or "default",
        str(anomaly_type or "anomaly").strip() or "anomaly",
    )


@dataclass
class CooldownPolicy:
    """Не чаще одного уведомления на ключ за ``ttl_seconds``.

    ``ttl_seconds <= 0`` полностью отключает подавление.
    ``max_keys`` ограничивает память: при переполнении словарь чистится
    от самых старых записей (защита от неограниченного роста при большом
    числе сервисов).
    """

    ttl_seconds: float = 15 * 60.0
    max_keys: int = 10_000
    _last_sent: dict[tuple[str, str], float] = field(
        default_factory=dict, init=False, repr=False
    )
    _suppressed: dict[tuple[str, str], int] = field(
        default_factory=dict, init=False, repr=False
    )
    _lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False
    )

    @classmethod
    def from_config(cls, config) -> "CooldownPolicy":
        """Политика из Config: ``alert_cooldown_minutes`` (0 — выключено)."""
        minutes = float(getattr(config, "alert_cooldown_minutes", 15) or 0)
        return cls(ttl_seconds=max(minutes, 0.0) * 60.0)

    def allow(
        self,
        service: str | None,
        anomaly_type: str | None,
        now: float | None = None,
    ) -> bool:
        """Проверить и зафиксировать отправку.

        Возвращает ``True``, если уведомление можно отправлять (и сразу
        запоминает время), и ``False``, если оно подавлено cooldown-ом.
        """
        if self.ttl_seconds <= 0:
            return True
        key = alert_key(service, anomaly_type)
        moment = time.monotonic() if now is None else float(now)
        with self._lock:
            last = self._last_sent.get(key)
            if last is not None and moment - last < self.ttl_seconds:
                self._suppressed[key] = self._suppressed.get(key, 0) + 1
                return False
            self._last_sent[key] = moment
            self._trim(moment)
            return True

    def _trim(self, now: float) -> None:
        if len(self._last_sent) <= self.max_keys:
            return
        # Сначала выбрасываем записи, у которых cooldown уже истёк.
        expired = [
            key
            for key, stamp in self._last_sent.items()
            if now - stamp >= self.ttl_seconds
        ]
        for key in expired:
            self._last_sent.pop(key, None)
        if len(self._last_sent) <= self.max_keys:
            return
        oldest = sorted(self._last_sent.items(), key=lambda item: item[1])
        for key, _ in oldest[: len(self._last_sent) - self.max_keys]:
            self._last_sent.pop(key, None)

    def remaining(
        self,
        service: str | None,
        anomaly_type: str | None,
        now: float | None = None,
    ) -> float:
        """Сколько секунд осталось до следующего разрешённого уведомления."""
        if self.ttl_seconds <= 0:
            return 0.0
        key = alert_key(service, anomaly_type)
        moment = time.monotonic() if now is None else float(now)
        with self._lock:
            last = self._last_sent.get(key)
        if last is None:
            return 0.0
        return max(0.0, self.ttl_seconds - (moment - last))

    def suppressed_count(self) -> int:
        with self._lock:
            return int(sum(self._suppressed.values()))

    def reset(self) -> None:
        """Сбросить историю (например, при смене порога или сервиса)."""
        with self._lock:
            self._last_sent.clear()
            self._suppressed.clear()

    def snapshot(self, now: float | None = None) -> dict:
        """Состояние политики для дашборда (F-ALR-04)."""
        moment = time.monotonic() if now is None else float(now)
        with self._lock:
            return {
                "ttl_seconds": float(self.ttl_seconds),
                "tracked": len(self._last_sent),
                "suppressed_total": int(sum(self._suppressed.values())),
                "active": [
                    {
                        "service": key[0],
                        "anomaly_type": key[1],
                        "remaining_s": round(
                            max(0.0, self.ttl_seconds - (moment - stamp)), 1
                        ),
                    }
                    for key, stamp in sorted(self._last_sent.items())
                    if moment - stamp < self.ttl_seconds
                ],
            }
