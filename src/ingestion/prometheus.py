"""Адаптер Prometheus HTTP API (F-ING-01).

Клиент обращается к ``/api/v1/query_range`` и ``/api/v1/status/buildinfo``
и переводит матричный ответ Prometheus в таблицу временного ряда.
Сетевой слой построен на стандартной библиотеке (urllib), поэтому модуль
не требует дополнительных зависимостей.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from config import DEFAULT_PROMETHEUS_QUERIES


class PrometheusError(RuntimeError):
    """Ошибка обращения к Prometheus (сеть, HTTP-статус, формат ответа)."""


@dataclass
class PrometheusClient:
    """Минимальный клиент Prometheus HTTP API."""

    base_url: str = "http://localhost:9090"
    timeout: float = 10.0
    bearer_token: str = ""
    headers: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.base_url = self.base_url.rstrip("/")
        if not self.base_url.startswith(("http://", "https://")):
            self.base_url = "http://" + self.base_url

    # ------------------------------------------------------------------
    # низкий уровень
    # ------------------------------------------------------------------
    def _request(self, path: str, params: Mapping[str, str] | None = None) -> dict:
        url = f"{self.base_url}{path}"
        if params:
            url = f"{url}?{urlencode(params)}"
        headers = {"Accept": "application/json", **self.headers}
        if self.bearer_token:
            headers["Authorization"] = f"Bearer {self.bearer_token}"
        request = Request(url, headers=headers, method="GET")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                body = response.read().decode("utf-8", errors="replace")
                status = response.status
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
            raise PrometheusError(
                f"Prometheus вернул HTTP {exc.code} для {path}: {detail}"
            ) from exc
        except (URLError, TimeoutError, OSError) as exc:
            raise PrometheusError(
                f"Не удалось подключиться к Prometheus по адресу {self.base_url}: {exc}"
            ) from exc

        if status >= 400:
            raise PrometheusError(f"Prometheus вернул HTTP {status} для {path}")
        try:
            payload = json.loads(body)
        except json.JSONDecodeError as exc:
            raise PrometheusError(
                f"Ответ {path} не является JSON (возможно, это не Prometheus)"
            ) from exc
        return payload

    # ------------------------------------------------------------------
    # диагностика подключения (используется страницей «Источники данных»)
    # ------------------------------------------------------------------
    def test_connection(self) -> dict:
        """Проверяет доступность и возвращает структурированный результат."""
        started = time.perf_counter()
        result: dict = {
            "ok": False,
            "url": self.base_url,
            "checked_at": datetime.now().isoformat(timespec="seconds"),
        }
        try:
            payload = self._request("/api/v1/status/buildinfo")
            data = payload.get("data", {}) if isinstance(payload, dict) else {}
            result.update(
                {
                    "ok": True,
                    "version": data.get("version", "unknown"),
                    "revision": data.get("revision", ""),
                }
            )
        except PrometheusError as exc:
            # Часть сборок Prometheus не отдаёт buildinfo — пробуем health-эндпоинт.
            error = str(exc)
            try:
                self._request("/-/healthy")
                result.update({"ok": True, "version": "unknown"})
            except PrometheusError:
                result["error"] = error
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 1)
        return result

    # ------------------------------------------------------------------
    # запросы
    # ------------------------------------------------------------------
    def query_range(
        self,
        query: str,
        start: datetime | float,
        end: datetime | float,
        step: str | int = "60s",
    ) -> pd.DataFrame:
        """Выполняет ``/api/v1/query_range`` и возвращает длинную таблицу.

        Несколько рядов (например, по инстансам) сохраняются: в столбце
        ``series`` остаётся подпись метрик Prometheus.
        """
        start_ts = _to_unix(start)
        end_ts = _to_unix(end)
        if end_ts <= start_ts:
            raise PrometheusError("Конец интервала должен быть позже начала")
        payload = self._request(
            "/api/v1/query_range",
            {
                "query": query,
                "start": f"{start_ts:.3f}",
                "end": f"{end_ts:.3f}",
                "step": str(step),
            },
        )
        if payload.get("status") != "success":
            raise PrometheusError(
                f"Prometheus вернул статус {payload.get('status')!r}: "
                f"{payload.get('error', '')}"
            )
        result = (payload.get("data") or {}).get("result") or []
        rows: list[dict] = []
        for series in result:
            labels = series.get("metric") or {}
            label = ",".join(f"{key}={value}" for key, value in sorted(labels.items()))
            for timestamp, value in series.get("values") or []:
                try:
                    numeric = float(value)
                except (TypeError, ValueError):
                    continue
                rows.append(
                    {
                        "timestamp": pd.to_datetime(float(timestamp), unit="s"),
                        "value": numeric,
                        "series": label,
                    }
                )
        if not rows:
            return pd.DataFrame(columns=["timestamp", "value", "series"])
        frame = pd.DataFrame(rows)
        return frame.sort_values("timestamp").reset_index(drop=True)

    def fetch(
        self,
        queries: Mapping[str, str] | None = None,
        start: datetime | float | None = None,
        end: datetime | float | None = None,
        step: str | int = "60s",
    ) -> tuple[pd.DataFrame, dict]:
        """Снимает набор метрик и собирает широкую таблицу.

        ``queries`` — соответствие «внутренний признак → PromQL».
        Возвращает ``(frame, report)``; ошибки по отдельным метрикам
        попадают в ``report["warnings"]`` и не прерывают остальные запросы.
        """
        queries = dict(queries or DEFAULT_PROMETHEUS_QUERIES)
        now = datetime.now()
        end = end or now
        from datetime import timedelta

        start = start or (end - timedelta(hours=1))

        columns: dict[str, pd.Series] = {}
        report: dict = {
            "source": "prometheus",
            "url": self.base_url,
            "start": str(start),
            "end": str(end),
            "step": str(step),
            "metrics": {},
            "warnings": [],
        }
        for feature, query in queries.items():
            try:
                part = self.query_range(query, start, end, step)
            except PrometheusError as exc:
                report["warnings"].append(f"{feature}: {exc}")
                report["metrics"][feature] = {"points": 0, "series": 0, "error": str(exc)}
                continue
            if part.empty:
                report["warnings"].append(f"{feature}: запрос не вернул данных")
                report["metrics"][feature] = {"points": 0, "series": 0}
                continue
            # Несколько рядов (инстансы) суммируем — для агрегированных
            # запросов ряд один и поведение не меняется.
            series = part.groupby("timestamp")["value"].sum().sort_index()
            columns[feature] = series
            report["metrics"][feature] = {
                "points": int(len(series)),
                "series": int(part["series"].nunique()),
                "query": query,
            }

        if not columns:
            return pd.DataFrame(columns=["timestamp"]), report
        wide = pd.DataFrame(columns).sort_index()
        wide.index.name = "timestamp"
        return wide.reset_index(), report


def _to_unix(value: datetime | float | int) -> float:
    if isinstance(value, (int, float)):
        return float(value)
    return value.timestamp()


def load_queries_file(path: str | Path) -> dict[str, str]:
    """Читает JSON-файл ``{"cpu_percent": "PromQL", ...}``."""
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise PrometheusError("Файл запросов должен содержать JSON-объект")
    return {str(key): str(value) for key, value in data.items()}
