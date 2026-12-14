"""Тесты журнала уведомлений и интеграции диспетчера (F-ALR-04).

Проверяют AlertLog (JSONL-хранение, ротация, очистка, потокобезопасность)
и связку AlertManager → журнал: статусы доставки, счётчики, force-режим
кнопки «Тестовый алерт».
"""
from __future__ import annotations

import json
import threading

from config import Config
from src.alerting import (
    AlertDelivery,
    AlertLog,
    AlertManager,
    Channel,
    ChannelResult,
    CooldownPolicy,
)


class StubChannel(Channel):
    """Канал-заглушка: запоминает события, возвращает заданный результат."""

    def __init__(self, name: str = "webhook", ok: bool = True) -> None:
        self.name = name
        self.ok = ok
        self.sent: list[dict] = []

    def send(self, alert: dict) -> ChannelResult:
        self.sent.append(dict(alert))
        return ChannelResult(self.name, self.ok, "stub")


def _alert(**overrides) -> dict:
    alert = {
        "service": "checkout",
        "anomaly_type": "reconstruction",
        "score": 0.5,
        "threshold": 0.2,
    }
    alert.update(overrides)
    return alert


def _manager(tmp_path, channels=None, ttl: float = 900.0):
    cfg = Config()
    cfg.alerting_enabled = True
    log = AlertLog(tmp_path / "alerts.jsonl")
    manager = AlertManager(
        cfg,
        channels=[StubChannel()] if channels is None else channels,
        cooldown=CooldownPolicy(ttl_seconds=ttl),
        log=log,
        clock=lambda: 0.0,
    )
    return manager, log


# ---------- AlertLog ----------


def test_record_writes_full_entry(tmp_path) -> None:
    manager, log = _manager(tmp_path)
    alert = _alert(top_features=["cpu_percent"], message="проверка")
    manager.dispatch(alert)

    entries = log.entries()
    assert len(entries) == 1
    entry = entries[0]
    assert entry["status"] == "sent"
    assert entry["service"] == "checkout"
    assert entry["anomaly_type"] == "reconstruction"
    assert entry["score"] == 0.5
    assert entry["threshold"] == 0.2
    assert entry["source"] == "detect"
    assert entry["test"] is False
    assert entry["alert"]["message"] == "проверка"
    assert entry["results"] == [{"channel": "webhook", "ok": True, "detail": "stub"}]
    assert entry["ts"]  # ISO-время проставлено


def test_entries_limit_and_order(tmp_path) -> None:
    manager, log = _manager(tmp_path, ttl=0.0)
    for i in range(5):
        manager.dispatch(_alert(service=f"svc-{i}"))
    entries = log.entries(limit=2)
    assert [entry["service"] for entry in entries] == ["svc-3", "svc-4"]


def test_entries_missing_file(tmp_path) -> None:
    log = AlertLog(tmp_path / "missing" / "alerts.jsonl")
    assert log.entries() == []
    assert log.stats() == {"total": 0, "by_status": {}}


def test_corrupted_lines_are_skipped(tmp_path) -> None:
    path = tmp_path / "alerts.jsonl"
    good = {"ts": "2026-12-14T12:00:00", "status": "sent", "service": "a"}
    path.write_text(
        json.dumps(good, ensure_ascii=False) + "\n{битая строка\n\n",
        encoding="utf-8",
    )
    log = AlertLog(path)
    assert log.entries() == [good]
    assert log.stats()["total"] == 1


def test_stats_counts_by_status(tmp_path) -> None:
    manager, log = _manager(tmp_path)
    manager.dispatch(_alert())            # sent
    manager.dispatch(_alert())            # suppressed (часы заморожены)
    manager.dispatch(_alert(service="b"))  # sent
    stats = log.stats()
    assert stats["total"] == 3
    assert stats["by_status"] == {"sent": 2, "suppressed": 1}


def test_clear_removes_file_and_backup(tmp_path) -> None:
    manager, log = _manager(tmp_path)
    manager.dispatch(_alert())
    backup = log.path.with_name(log.path.name + ".1")
    backup.write_text("{}\n", encoding="utf-8")
    log.clear()
    assert not log.path.exists()
    assert not backup.exists()
    assert log.entries() == []
    log.clear()  # повторная очистка не падает


def test_rotation_keeps_single_backup(tmp_path) -> None:
    log = AlertLog(tmp_path / "alerts.jsonl", max_bytes=600)
    manager = AlertManager(
        Config(),
        channels=[StubChannel()],
        cooldown=CooldownPolicy(ttl_seconds=0.0),
        log=log,
    )
    for i in range(12):
        manager.dispatch(_alert(service=f"svc-{i}", message="длинное сообщение " * 3))
    backup = log.path.with_name(log.path.name + ".1")
    assert backup.exists()
    assert log.path.stat().st_size <= 600 + 4096  # текущий файл небольшой
    # все строки в обоих файлах — валидный JSON
    for path in (log.path, backup):
        for line in path.read_text(encoding="utf-8").splitlines():
            json.loads(line)


def test_record_test_flag_and_source(tmp_path) -> None:
    manager, log = _manager(tmp_path)
    manager.dispatch(_alert(test=True, source="test"), force=True)
    entry = log.entries()[0]
    assert entry["test"] is True
    assert entry["source"] == "test"


def test_concurrent_records_are_all_valid(tmp_path) -> None:
    log = AlertLog(tmp_path / "alerts.jsonl")
    delivery = AlertDelivery(_alert(), [ChannelResult("webhook", True, "stub")])

    def worker() -> None:
        for _ in range(25):
            log.record(delivery)

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    entries = log.entries(limit=1000)
    assert len(entries) == 200
    assert all(entry["status"] == "sent" for entry in entries)


# ---------- AlertManager + журнал ----------


def test_suppressed_delivery_is_logged(tmp_path) -> None:
    channel = StubChannel()
    manager, log = _manager(tmp_path, channels=[channel])
    first = manager.dispatch(_alert())
    second = manager.dispatch(_alert())
    assert first.status == "sent"
    assert second.suppressed and second.status == "suppressed"
    assert len(channel.sent) == 1
    assert [entry["status"] for entry in log.entries()] == ["sent", "suppressed"]


def test_force_bypasses_cooldown_and_logs(tmp_path) -> None:
    channel = StubChannel()
    manager, log = _manager(tmp_path, channels=[channel])
    manager.dispatch(_alert())
    forced = manager.dispatch(_alert(), force=True)
    assert forced.status == "sent"
    assert len(channel.sent) == 2
    assert len(log.entries()) == 2


def test_no_channels_status_logged(tmp_path) -> None:
    manager, log = _manager(tmp_path, channels=[])
    delivery = manager.dispatch(_alert())
    assert delivery.status == "no_channels"
    assert log.entries()[0]["status"] == "no_channels"


def test_partial_and_error_statuses(tmp_path) -> None:
    manager, log = _manager(
        tmp_path, channels=[StubChannel("telegram", True), StubChannel("email", False)], ttl=0.0
    )
    assert manager.dispatch(_alert()).status == "partial"
    manager.channels = [StubChannel("email", False)]
    assert manager.dispatch(_alert()).status == "error"
    assert [entry["status"] for entry in log.entries()] == ["partial", "error"]


def test_counters_accumulate(tmp_path) -> None:
    manager, _ = _manager(tmp_path)
    manager.dispatch(_alert())
    manager.dispatch(_alert())
    manager.dispatch(_alert(service="other"))
    counters = manager.counters
    assert counters["total"] == 3
    assert counters["sent"] == 2
    assert counters["suppressed"] == 1
    snapshot = manager.snapshot()
    assert snapshot["counters"] == counters
    assert snapshot["enabled"] is True
    assert snapshot["channels"] == ["webhook"]
