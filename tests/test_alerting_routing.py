"""Тесты маршрутизации алертов по правилам (F-ALR-03)."""
from __future__ import annotations

import json

import pytest

from config import Config
from src.alerting import (
    AlertManager,
    AlertRoute,
    Channel,
    ChannelResult,
    CooldownPolicy,
    Router,
    apply_alert_env,
)


class NamedChannel(Channel):
    def __init__(self, name: str) -> None:
        self.name = name
        self.sent: list[dict] = []

    def send(self, alert: dict) -> ChannelResult:
        self.sent.append(dict(alert))
        return self._ok()


def _channels() -> list[NamedChannel]:
    return [NamedChannel("telegram"), NamedChannel("email"), NamedChannel("webhook")]


def _alert(service: str = "checkout", anomaly_type: str = "reconstruction") -> dict:
    return {"service": service, "anomaly_type": anomaly_type}


# ---------- AlertRoute ----------

def test_route_from_dict_normalizes_strings() -> None:
    route = AlertRoute.from_dict(
        {"services": "checkout", "anomaly_types": ["latency_spike"], "channels": "telegram"}
    )
    assert route.services == ("checkout",)
    assert route.anomaly_types == ("latency_spike",)
    assert route.channels == ("telegram",)


def test_route_matches_filters() -> None:
    route = AlertRoute(services=("checkout",), anomaly_types=("latency_spike",))
    assert route.matches(_alert("checkout", "latency_spike"))
    assert not route.matches(_alert("payments", "latency_spike"))
    assert not route.matches(_alert("checkout", "cpu_spike"))


def test_route_empty_filters_match_any() -> None:
    route = AlertRoute()
    assert route.matches(_alert("anything", "anything"))


def test_route_disabled_never_matches() -> None:
    route = AlertRoute(services=("checkout",), enabled=False)
    assert not route.matches(_alert("checkout"))


def test_route_rejects_non_dict() -> None:
    with pytest.raises(ValueError):
        AlertRoute.from_dict("oops")


# ---------- Router ----------

def test_router_without_rules_returns_all_channels() -> None:
    channels = _channels()
    assert Router().select(_alert(), channels) == channels


def test_router_selects_by_service() -> None:
    router = Router.from_list([
        {"services": ["payments"], "channels": ["telegram"]},
    ])
    channels = _channels()
    selected = router.select(_alert("payments"), channels)
    assert [c.name for c in selected] == ["telegram"]


def test_router_no_match_falls_back_to_all() -> None:
    router = Router.from_list([
        {"services": ["payments"], "channels": ["telegram"]},
    ])
    channels = _channels()
    assert router.select(_alert("checkout"), channels) == channels


def test_router_selects_by_anomaly_type() -> None:
    router = Router.from_list([
        {"anomaly_types": ["drift"], "channels": ["email"]},
    ])
    channels = _channels()
    assert [c.name for c in router.select(_alert(anomaly_type="drift"), channels)] == [
        "email"
    ]


def test_router_empty_channels_means_all() -> None:
    router = Router.from_list([{"services": ["checkout"], "channels": []}])
    channels = _channels()
    assert router.select(_alert("checkout"), channels) == channels


def test_router_unions_matching_rules_without_duplicates() -> None:
    router = Router.from_list([
        {"services": ["checkout"], "channels": ["telegram", "email"]},
        {"anomaly_types": ["reconstruction"], "channels": ["webhook", "telegram"]},
    ])
    channels = _channels()
    names = [c.name for c in router.select(_alert(), channels)]
    assert names == ["telegram", "email", "webhook"]


def test_router_ignores_unknown_channel_names() -> None:
    router = Router.from_list([{"channels": ["telegram", "pager"]}])
    channels = _channels()
    assert [c.name for c in router.select(_alert(), channels)] == ["telegram"]


def test_router_from_config() -> None:
    cfg = Config()
    cfg.alert_routes = ({"services": ["payments"], "channels": ["email"]},)
    router = Router.from_config(cfg)
    assert router.describe() == [
        {"services": ["payments"], "anomaly_types": [], "channels": ["email"], "enabled": True}
    ]


# ---------- интеграция с диспетчером ----------

def test_manager_routes_alert_to_selected_channel() -> None:
    cfg = Config()
    cfg.alert_routes = ({"services": ["payments"], "channels": ["telegram"]},)
    telegram = NamedChannel("telegram")
    email = NamedChannel("email")
    manager = AlertManager(cfg, channels=[telegram, email], clock=lambda: 0.0)
    delivery = manager.dispatch(_alert("payments"))
    assert delivery.ok
    assert len(telegram.sent) == 1 and not email.sent

    # Другой сервис не подпадает под правило → маршрут по умолчанию (все каналы)
    assert manager.dispatch(_alert("checkout")).ok
    assert len(telegram.sent) == 2 and len(email.sent) == 1


def test_manager_snapshot_contains_routes() -> None:
    cfg = Config()
    cfg.alert_routes = ({"services": ["checkout"], "channels": ["email"]},)
    manager = AlertManager(cfg, channels=_channels(), clock=lambda: 0.0)
    snapshot = manager.snapshot()
    assert snapshot["routes"][0]["services"] == ["checkout"]


def test_manager_cooldown_applies_per_pair_under_routing() -> None:
    cfg = Config()
    cfg.alert_routes = ({"anomaly_types": ["reconstruction"], "channels": ["webhook"]},)
    webhook = NamedChannel("webhook")
    manager = AlertManager(
        cfg,
        channels=[webhook, NamedChannel("telegram")],
        cooldown=CooldownPolicy(ttl_seconds=60),
        clock=lambda: 10.0,
    )
    assert manager.dispatch(_alert("a")).ok
    suppressed = manager.dispatch(_alert("a"))
    assert suppressed.suppressed
    assert len(webhook.sent) == 1


# ---------- ENV ----------

def test_routes_from_env(monkeypatch) -> None:
    rules = [
        {"services": ["checkout"], "channels": ["telegram"]},
        {"anomaly_types": ["drift"], "channels": ["email", "webhook"]},
    ]
    monkeypatch.setenv("TZ_ALERT_ROUTES", json.dumps(rules))
    cfg = apply_alert_env(Config())
    assert cfg.alert_routes == tuple(rules)


def test_invalid_routes_env_raises(monkeypatch) -> None:
    monkeypatch.setenv("TZ_ALERT_ROUTES", '"not-a-list"')
    with pytest.raises(ValueError):
        apply_alert_env(Config())
