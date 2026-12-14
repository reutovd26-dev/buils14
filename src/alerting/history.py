"""Журнал отправленных уведомлений (F-ALR-04).

Хранится в JSONL-файле (одно событие на строку) рядом с остальными отчётами:
``reports/alerts_log.jsonl``. Журнал потокобезопасен, переживает перезапуск
приложения и ротируется по размеру (одна резервная копия ``.1``), чтобы не
расти бесконечно. Чтение возвращает последние ``limit`` записей.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # pragma: no cover - только для аннотаций
    from .manager import AlertDelivery

MAX_BYTES_DEFAULT = 2 * 1024 * 1024


class AlertLog:
    """JSONL-журнал доставки алертов."""

    def __init__(self, path: str | Path, max_bytes: int = MAX_BYTES_DEFAULT) -> None:
        self.path = Path(path)
        self.max_bytes = int(max_bytes)
        self._lock = threading.RLock()
        self.path.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ запись

    def record(self, delivery: "AlertDelivery", source: str = "detect") -> dict:
        """Сохранить результат обработки события и вернуть запись."""
        entry = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "status": delivery.status,
            "service": str(delivery.alert.get("service") or "default"),
            "anomaly_type": str(delivery.alert.get("anomaly_type") or "anomaly"),
            "score": delivery.alert.get("score"),
            "threshold": delivery.alert.get("threshold"),
            "source": str(delivery.alert.get("source") or source),
            "test": bool(delivery.alert.get("test", False)),
            "alert": delivery.alert,
            "results": [result.as_dict() for result in delivery.results],
            "reason": delivery.reason,
        }
        line = json.dumps(entry, ensure_ascii=False, default=str)
        with self._lock:
            self._rotate_if_needed(len(line.encode("utf-8")) + 1)
            with open(self.path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")
        return entry

    def _rotate_if_needed(self, incoming_bytes: int) -> None:
        try:
            size = self.path.stat().st_size
        except OSError:
            return
        if size + incoming_bytes <= self.max_bytes:
            return
        backup = self.path.with_name(self.path.name + ".1")
        try:
            if backup.exists():
                backup.unlink()
            self.path.replace(backup)
        except OSError:
            # Ротация — вспомогательная операция: не валим доставку из-за неё.
            pass

    # ------------------------------------------------------------------ чтение

    def entries(self, limit: int = 100) -> list[dict]:
        """Последние ``limit`` записей (старые → новые)."""
        limit = max(1, int(limit))
        with self._lock:
            if not self.path.exists():
                return []
            try:
                lines = self.path.read_text(encoding="utf-8").splitlines()
            except OSError:
                return []
        result: list[dict] = []
        for line in lines[-limit:]:
            line = line.strip()
            if not line:
                continue
            try:
                result.append(json.loads(line))
            except ValueError:
                continue
        return result

    def stats(self) -> dict:
        """Сводка по журналу: всего и по статусам."""
        entries = self.entries(limit=10_000)
        counts: dict[str, int] = {}
        for entry in entries:
            status = str(entry.get("status", "unknown"))
            counts[status] = counts.get(status, 0) + 1
        return {"total": len(entries), "by_status": counts}

    # ------------------------------------------------------------------ очистка

    def clear(self) -> None:
        with self._lock:
            for path in (self.path, self.path.with_name(self.path.name + ".1")):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
                except OSError:
                    pass
