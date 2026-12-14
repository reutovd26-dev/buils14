"""Разбор времени и длительностей для CLI и источников данных (F-ING)."""
from __future__ import annotations

import re
from datetime import datetime, timedelta

_DURATION_RE = re.compile(r"^(?P<sign>[+-])?(?P<value>\d+)(?P<unit>[smhdw])$")
_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 7 * 86400}


class TimeParseError(ValueError):
    """Некорректная запись времени или длительности."""


def parse_duration(value: str) -> timedelta:
    """Разбирает ``90s`` / ``5m`` / ``2h`` / ``1d`` / ``1w`` в timedelta."""
    match = _DURATION_RE.match(value.strip())
    if not match:
        raise TimeParseError(
            f"Не удалось разобрать длительность {value!r}; "
            "ожидается формат вида 30m, 6h, 7d"
        )
    seconds = int(match.group("value")) * _UNIT_SECONDS[match.group("unit")]
    if match.group("sign") == "-":
        seconds = -seconds
    return timedelta(seconds=seconds)


def parse_time(value: str | datetime | None, now: datetime | None = None) -> datetime:
    """Приводит строку времени к ``datetime``.

    Поддерживаются: ISO 8601 (в том числе с суффиксом ``Z``), ``now``,
    ``now-2h`` и относительные смещения ``-30m``, ``-24h``, ``-7d``.
    """
    now = now or datetime.now()
    if value is None:
        return now
    if isinstance(value, datetime):
        return value
    text = value.strip()
    if not text or text.lower() == "now":
        return now
    lowered = text.lower()
    if lowered.startswith("now"):
        suffix = text[3:].strip()
        if not suffix:
            return now
        return now + parse_duration(suffix)
    if text[0] in "+-":
        return now + parse_duration(text)
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).replace(tzinfo=None)
    except ValueError as exc:
        raise TimeParseError(
            f"Не удалось разобрать время {value!r}; "
            "используйте ISO 8601 или относительное смещение (-6h)"
        ) from exc


def format_time(value: datetime) -> str:
    """Единый формат отметок времени в CSV и отчётах."""
    return value.strftime("%Y-%m-%dT%H:%M:%S")
