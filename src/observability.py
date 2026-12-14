"""NF-05: метрики Prometheus для веб- и десктоп-приложения.

Экспозиция ``/metrics`` в текстовом формате Prometheus 0.0.4 без внешних
зависимостей (в light-сборке нет prometheus_client):

* ``anomaly_score{service}`` — последняя оценка аномальности (gauge);
* ``reconstruction_error{service}`` — последняя ошибка реконструкции (gauge);
* ``inference_latency_seconds{service}`` — гистограмма времени инференса
  (buckets в секундах, p50/p95/p99 считаются в Grafana);
* ``alerts_sent_total{channel,status}`` — попытки доставки по каналам;
* ``alerts_suppressed_total{reason}`` — подавленные/неотправленные алерты;
* ``http_requests_total{endpoint,method,status}`` и
  ``http_request_duration_seconds{endpoint}`` — HTTP-трафик дашборда.

Модуль намеренно не зависит от Flask на уровне импорта: Flask нужен только
функции :func:`register_observability`.
"""
from __future__ import annotations

import threading
import time
from typing import Iterable

LATENCY_BUCKETS = (
    0.001, 0.0025, 0.005, 0.01, 0.025, 0.05,
    0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
)
HTTP_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


def _escape(value: str) -> str:
    return str(value).replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _labels_key(labels: dict | None) -> tuple[tuple[str, str], ...]:
    return tuple(sorted((str(k), str(v)) for k, v in (labels or {}).items()))


def _format_labels(key: Iterable[tuple[str, str]], extra: tuple[str, str] | None = None) -> str:
    items = list(key)
    if extra is not None:
        items.append(extra)
    if not items:
        return ""
    body = ",".join(f'{name}="{_escape(value)}"' for name, value in items)
    return "{" + body + "}"


class MetricsRegistry:
    """Потокобезопасный реестр счётчиков, gauge'ов и гистограмм."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._counters: dict[tuple[str, tuple], float] = {}
        self._gauges: dict[tuple[str, tuple], float] = {}
        self._histograms: dict[tuple[str, tuple], dict] = {}

    # --- примитивы ---

    def increment(self, name: str, labels: dict | None = None, value: float = 1.0) -> None:
        key = (name, _labels_key(labels))
        with self._lock:
            self._counters[key] = self._counters.get(key, 0.0) + float(value)

    def set_gauge(self, name: str, value: float, labels: dict | None = None) -> None:
        key = (name, _labels_key(labels))
        with self._lock:
            self._gauges[key] = float(value)

    def observe(
        self,
        name: str,
        value: float,
        labels: dict | None = None,
        buckets: tuple[float, ...] = LATENCY_BUCKETS,
    ) -> None:
        key = (name, _labels_key(labels))
        value = float(value)
        with self._lock:
            hist = self._histograms.get(key)
            if hist is None:
                hist = {"buckets": list(buckets), "counts": [0] * len(buckets), "sum": 0.0, "count": 0}
                self._histograms[key] = hist
            for index, edge in enumerate(hist["buckets"]):
                if value <= edge:
                    hist["counts"][index] += 1
            hist["sum"] += value
            hist["count"] += 1

    # --- предметные помощники ---

    def observe_inference(self, seconds: float, score: float | None = None,
                          service: str = "default") -> None:
        labels = {"service": service or "default"}
        self.observe("inference_latency_seconds", seconds, labels)
        if score is not None and score == score:  # не NaN
            self.set_gauge("anomaly_score", score, labels)
            self.set_gauge("reconstruction_error", score, labels)

    def record_delivery(self, delivery) -> None:
        """Учесть результат AlertManager.dispatch (F-ALR-02).

        Доставка — duck-typed объект (AlertDelivery или замена в тестах):
        читаем атрибуты через getattr, чтобы метрики не ломали отправку алерта.
        """
        if delivery is None:
            return
        if getattr(delivery, "suppressed", False):
            self.increment("alerts_suppressed_total", {"reason": "cooldown"})
            return
        results = getattr(delivery, "results", None) or []
        if not results:
            reason = str(getattr(delivery, "reason", "") or "no_channels").strip() or "no_channels"
            self.increment("alerts_suppressed_total", {"reason": reason})
            return
        for result in results:
            self.increment(
                "alerts_sent_total",
                {"channel": getattr(result, "channel", "unknown"),
                 "status": "sent" if getattr(result, "ok", False) else "failed"},
            )

    # --- экспозиция ---

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._gauges.clear()
            self._histograms.clear()

    def seed_defaults(self) -> None:
        """NF-05: семьи метрик видны в /metrics ещё до первого запроса.

        Prometheus-экспортёры публикуют HELP/TYPE и нулевые значения сразу
        после старта — иначе панели Grafana до первого инференса пусты.
        """
        with self._lock:
            for name in ("anomaly_score", "reconstruction_error"):
                self._gauges.setdefault((name, ()), 0.0)
            for name in ("alerts_sent_total", "alerts_suppressed_total",
                         "http_requests_total"):
                self._counters.setdefault((name, ()), 0.0)
            for name, buckets in (
                ("inference_latency_seconds", LATENCY_BUCKETS),
                ("http_request_duration_seconds", HTTP_BUCKETS),
            ):
                self._histograms.setdefault(
                    (name, ()),
                    {"buckets": list(buckets), "counts": [0] * len(buckets),
                     "sum": 0.0, "count": 0},
                )

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            counters = dict(self._counters)
            gauges = dict(self._gauges)
            histograms = {k: {**v, "counts": list(v["counts"])} for k, v in self._histograms.items()}

        help_text = {
            "anomaly_score": "Last anomaly score (reconstruction MSE).",
            "reconstruction_error": "Last reconstruction error of the autoencoder.",
            "inference_latency_seconds": "Model inference latency.",
            "alerts_sent_total": "Alert delivery attempts by channel and status.",
            "alerts_suppressed_total": "Suppressed or unroutable alerts.",
            "http_requests_total": "HTTP requests served by the dashboard.",
            "http_request_duration_seconds": "HTTP request duration.",
        }
        types = {
            "anomaly_score": "gauge",
            "reconstruction_error": "gauge",
            "inference_latency_seconds": "histogram",
            "alerts_sent_total": "counter",
            "alerts_suppressed_total": "counter",
            "http_requests_total": "counter",
            "http_request_duration_seconds": "histogram",
        }
        names = sorted({name for name, _ in list(counters) + list(gauges) + list(histograms)})
        for name in names:
            lines.append(f"# HELP {name} {help_text.get(name, name)}")
            lines.append(f"# TYPE {name} {types.get(name, 'gauge')}")

            for (cname, labels), value in sorted(counters.items()):
                if cname == name:
                    lines.append(f"{name}{_format_labels(labels)} {value:g}")
            for (gname, labels), value in sorted(gauges.items()):
                if gname == name:
                    lines.append(f"{name}{_format_labels(labels)} {value:g}")
            for (hname, labels), hist in sorted(histograms.items()):
                if hname != name:
                    continue
                for edge, count in zip(hist["buckets"], hist["counts"]):
                    lines.append(
                        f"{name}_bucket{_format_labels(labels, ('le', f'{edge:g}'))} {count}"
                    )
                lines.append(
                    f"{name}_bucket{_format_labels(labels, ('le', '+Inf'))} {hist['count']}"
                )
                lines.append(f"{name}_sum{_format_labels(labels)} {hist['sum']:g}")
                lines.append(f"{name}_count{_format_labels(labels)} {hist['count']}")
        return "\n".join(lines) + ("\n" if lines else "")


METRICS = MetricsRegistry()


def observe_inference(seconds: float, score: float | None = None,
                      service: str = "default") -> None:
    METRICS.observe_inference(seconds, score, service)


def record_delivery(delivery) -> None:
    METRICS.record_delivery(delivery)


def metrics_response():
    """Flask-response с текстом метрик (импорт Flask — ленивый)."""
    from flask import Response

    METRICS.seed_defaults()
    return Response(METRICS.render(), mimetype="text/plain; version=0.0.4; charset=utf-8")


def register_observability(app) -> None:
    """Подключить /metrics и HTTP-инструментацию к Flask-приложению."""
    from flask import g, request

    if "prometheus_metrics" in app.view_functions:
        return

    METRICS.seed_defaults()
    app.add_url_rule("/metrics", "prometheus_metrics", metrics_response)

    @app.before_request
    def _start_timer():  # pragma: no cover - выполняется на каждом запросе
        g._metrics_started = time.perf_counter()

    @app.after_request
    def _record_request(response):  # pragma: no cover - выполняется на каждом запросе
        started = getattr(g, "_metrics_started", None)
        if started is not None:
            rule = request.url_rule.rule if request.url_rule is not None else request.path
            METRICS.increment(
                "http_requests_total",
                {"endpoint": rule, "method": request.method, "status": response.status_code},
            )
            METRICS.observe(
                "http_request_duration_seconds",
                time.perf_counter() - started,
                {"endpoint": rule},
                buckets=HTTP_BUCKETS,
            )
        return response
