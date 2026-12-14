"""Тесты cooldown-политики и диспетчера алертов (F-ALR-02)."""
from __future__ import annotations

import pytest

from config import Config
from src.alerting import (
    AlertManager,
    Channel,
    ChannelResult,
    CooldownPolicy,
    alert_key,
)


class FakeChannel(Channel):
    name = "fake"

    def __init__(self) -> None:
        self.sent: list[dict] = []

    def send(self, alert: dict) -> ChannelResult:
        self.sent.append(dict(alert))
        return self._ok("ok")


def _alert(service: str = "checkout", anomaly_type: str = "reconstruction") -> dict:
    return {"service": service, "anomaly_type": anomaly_type, "score": 0.4}


# ---------- ключ ----------

def test_alert_key_normalizes_empty_values() -> None:
    assert alert_key(None, None) == ("default", "anomaly")
    assert alert_key("", "  ") == ("default", "anomaly")
    assert alert_key(" checkout ", "latency_spike") == ("checkout", "latency_spike")


# ---------- CooldownPolicy ----------

def test_cooldown_allows_first_and_suppresses_repeat() -> None:
    policy = CooldownPolicy(ttl_seconds=60)
    assert policy.allow("checkout", "reconstruction", now=100.0) is True
    assert policy.allow("checkout", "reconstruction", now=130.0) is False
    assert policy.suppressed_count() == 1


def test_cooldown_allows_after_ttl() -> None:
    policy = CooldownPolicy(ttl_seconds=60)
    assert policy.allow("checkout", "reconstruction", now=100.0) is True
    assert policy.allow("checkout", "reconstruction", now=161.0) is True


def test_cooldown_separate_keys() -> None:
    policy = CooldownPolicy(ttl_seconds=60)
    assert policy.allow("checkout", "reconstruction", now=0.0) is True
    assert policy.allow("payments", "reconstruction", now=0.0) is True
    assert policy.allow("checkout", "latency_spike", now=0.0) is True


def test_cooldown_disabled() -> None:
    policy = CooldownPolicy(ttl_seconds=0)
    for moment in range(5):
        assert policy.allow("checkout", "reconstruction", now=moment) is True


def test_cooldown_remaining() -> None:
    policy = CooldownPolicy(ttl_seconds=600)
    policy.allow("checkout", "reconstruction", now=100.0)
    assert policy.remaining("checkout", "reconstruction", now=160.0) == pytest.approx(540)
    assert policy.remaining("checkout", "reconstruction", now=900.0) == 0.0


def test_cooldown_reset_and_snapshot() -> None:
    policy = CooldownPolicy(ttl_seconds=60)
    policy.allow("checkout", "reconstruction", now=0.0)
    policy.allow("checkout", "reconstruction", now=10.0)
    snapshot = policy.snapshot(now=10.0)
    assert snapshot["tracked"] == 1
    assert snapshot["suppressed_total"] == 1
    assert snapshot["active"][0]["service"] == "checkout"
    assert snapshot["active"][0]["remaining_s"] == 50.0
    policy.reset()
    assert policy.snapshot()["tracked"] == 0


def test_cooldown_trim_memory() -> None:
    policy = CooldownPolicy(ttl_seconds=10, max_keys=2)
    for i in range(5):
        assert policy.allow(f"svc-{i}", "reconstruction", now=float(i)) is True
    assert policy.snapshot(now=10.0)["tracked"] <= 2


def test_cooldown_from_config(monkeypatch) -> None:
    cfg = Config()
    cfg.alert_cooldown_minutes = 2
    policy = CooldownPolicy.from_config(cfg)
    assert policy.ttl_seconds == 120.0


# ---------- AlertManager ----------

def test_manager_sends_to_all_channels() -> None:
    first, second = FakeChannel(), FakeChannel()
    manager = AlertManager(Config(), channels=[first, second], clock=lambda: 0.0)
    delivery = manager.dispatch(_alert())
    assert delivery.ok and not delivery.suppressed
    assert len(first.sent) == 1 and len(second.sent) == 1
    assert first.sent[0]["service"] == "checkout"


def test_manager_suppresses_repeat_by_pair() -> None:
    channel = FakeChannel()
    now = {"t": 0.0}
    manager = AlertManager(
        Config(),
        channels=[channel],
        cooldown=CooldownPolicy(ttl_seconds=60),
        clock=lambda: now["t"],
    )
    assert manager.dispatch(_alert()).ok
    now["t"] = 30.0
    duplicate = manager.dispatch(_alert())
    assert duplicate.suppressed and duplicate.reason == "cooldown"
    assert len(channel.sent) == 1
    # другой тип аномалии проходит
    now["t"] = 40.0
    assert manager.dispatch(_alert(anomaly_type="latency_spike")).ok
    assert len(channel.sent) == 2
    # спустя cooldown повтор снова разрешён
    now["t"] = 100.0
    assert manager.dispatch(_alert()).ok


def test_manager_without_channels_does_not_consume_cooldown() -> None:
    manager = AlertManager(Config(), channels=[], clock=lambda: 0.0)
    delivery = manager.dispatch(_alert())
    assert not delivery.ok and delivery.reason == "каналы не настроены"
    # добавили канал — первое же событие должно пройти
    channel = FakeChannel()
    manager.channels = [channel]
    assert manager.dispatch(_alert()).ok


def test_manager_snapshot() -> None:
    manager = AlertManager(
        Config(), channels=[FakeChannel()], cooldown=CooldownPolicy(ttl_seconds=60),
        clock=lambda: 0.0,
    )
    snapshot = manager.snapshot()
    assert snapshot["channels"] == ["fake"]
    assert snapshot["cooldown"]["ttl_seconds"] == 60.0
