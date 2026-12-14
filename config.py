"""Центральная конфигурация проекта.

Все параметры собраны в одном месте, чтобы их было легко менять
для экспериментов в дипломной работе.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


# Маппинг «внешнее имя метрики → внутренний признак» для OTLP и
# произвольных источников (F-ING-03). Ключи — имена, которые приходят
# от источника, значения — столбцы из src.data.FEATURES.
DEFAULT_METRIC_MAPPING: dict[str, str] = {
    "system.cpu.utilization": "cpu_percent",
    "system.cpu.percent": "cpu_percent",
    "system.memory.usage": "memory_mb",
    "system.memory.used_bytes": "memory_mb",
    "http.server.request.duration": "latency_p95_ms",
    "http.server.duration": "latency_p95_ms",
    "http.server.requests": "request_rate_rps",
    "http.server.request.rate": "request_rate_rps",
    "http.server.errors": "error_rate_pct",
    "http.server.error.ratio": "error_rate_pct",
    "queue.size": "queue_size",
    "messaging.queue.size": "queue_size",
    "system.disk.io": "disk_io_mbs",
    "system.disk.throughput": "disk_io_mbs",
    "jvm.gc.pause": "gc_pause_ms",
    "runtime.jvm.gc.pause": "gc_pause_ms",
    "thread.pool.busy": "thread_pool_busy_pct",
    "tomcat.threads.busy.ratio": "thread_pool_busy_pct",
    "system.network.io": "network_kb_s",
    "system.network.throughput": "network_kb_s",
}

# Коэффициенты пересчёта единиц измерения для внешних метрик.
# Применяются после маппинга: internal_value = external_value * scale.
DEFAULT_METRIC_SCALES: dict[str, float] = {
    "system.cpu.utilization": 100.0,          # доля 0..1 → %
    "system.cpu.percent": 1.0,
    "system.memory.usage": 1.0 / 1024 / 1024,  # байты → МБ
    "system.memory.used_bytes": 1.0 / 1024 / 1024,
    "http.server.request.duration": 1000.0,    # секунды → мс
    "http.server.duration": 1000.0,
    "http.server.errors": 100.0,               # доля 0..1 → %
    "http.server.error.ratio": 100.0,
    "system.disk.io": 1.0 / 1024 / 1024,       # байты/с → МБ/с
    "system.disk.throughput": 1.0 / 1024 / 1024,
    "jvm.gc.pause": 1000.0,                    # секунды → мс
    "runtime.jvm.gc.pause": 1000.0,
    "thread.pool.busy": 100.0,                 # доля 0..1 → %
    "tomcat.threads.busy.ratio": 100.0,
    "system.network.io": 1.0 / 1024,           # байты/с → КБ/с
    "system.network.throughput": 1.0 / 1024,
}

# PromQL-запросы по умолчанию для node_exporter / типового HTTP-сервиса.
# Ключи — внутренние признаки, значения — выражения PromQL. Заменяются
# через конфиг или JSON-файл (--queries в ingest.py).
DEFAULT_PROMETHEUS_QUERIES: dict[str, str] = {
    "cpu_percent": '100 - (avg(rate(node_cpu_seconds_total{mode="idle"}[5m])) * 100)',
    "memory_mb": (
        "(node_memory_MemTotal_bytes - node_memory_MemAvailable_bytes) / 1024 / 1024"
    ),
    "latency_p95_ms": (
        "histogram_quantile(0.95, "
        "sum(rate(http_request_duration_seconds_bucket[5m])) by (le)) * 1000"
    ),
    "request_rate_rps": "sum(rate(http_requests_total[5m]))",
    "error_rate_pct": (
        '100 * sum(rate(http_requests_total{status=~"5.."}[5m])) '
        "/ sum(rate(http_requests_total[5m]))"
    ),
    "queue_size": "sum(queue_messages)",
    "disk_io_mbs": (
        "sum(rate(node_disk_read_bytes_total[5m]) "
        "+ rate(node_disk_written_bytes_total[5m])) / 1024 / 1024"
    ),
    "gc_pause_ms": (
        "sum(rate(jvm_gc_pause_seconds_sum[5m])) "
        "/ sum(rate(jvm_gc_pause_seconds_count[5m])) * 1000"
    ),
    "thread_pool_busy_pct": (
        "100 * sum(tomcat_threads_busy_threads) "
        "/ sum(tomcat_threads_config_max_threads)"
    ),
    "network_kb_s": (
        "sum(rate(node_network_receive_bytes_total[5m]) "
        "+ rate(node_network_transmit_bytes_total[5m])) / 1024"
    ),
}


def apply_runtime_env(config: Config) -> Config:
    """NF-01: переопределения из окружения для Docker/CI.

    Пути data/models/reports в контейнере задаются volume'ами (совпадают
    с BASE_DIR), поэтому здесь только адрес Prometheus — он в compose
    указывает на сервис ``prometheus`` внутри сети Docker.
    """
    import os

    value = os.environ.get("TZ_PROMETHEUS_URL", "").strip()
    if value:
        config.prometheus_url = value.rstrip("/")
    value = os.environ.get("TZ_PROMETHEUS_TIMEOUT", "").strip()
    if value:
        config.prometheus_timeout = float(value)
    return config


@dataclass
class Config:
    # --- пути (абсолютные, не зависят от CWD) ---
    data_dir: Path = field(default_factory=lambda: BASE_DIR / "data")
    model_dir: Path = field(default_factory=lambda: BASE_DIR / "models")
    report_dir: Path = field(default_factory=lambda: BASE_DIR / "reports")

    # --- разбиение данных по времени (доли от общего ряда) ---
    train_frac: float = 8 / 14
    val_frac: float = 3 / 14
    # оставшаяся часть (3/14) идёт в тест

    # --- скользящее окно ---
    window: int = 30          # длина окна, шагов (минут)
    stride: int = 1           # шаг окна

    # --- архитектура ---
    arch: str = "mlp"         # "mlp" | "lstm"
    latent_dim: int = 8       # размер латентного вектора
    hidden_dims: tuple[int, ...] = (64, 32)
    dropout: float = 0.1

    # --- обучение ---
    epochs: int = 100
    batch_size: int = 256
    lr: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 10        # ранняя остановка
    min_delta: float = 1e-6
    val_fraction: float = 0.15  # доля train-окон для валидации при обучении
    seed: int = 42

    # --- порог аномальности ---
    threshold_mode: str = "auto"      # "auto" (подбор по F1) | "quantile"
    threshold_quantile: float = 0.995

    # --- динамический порог (F-THR) ---
    threshold_method: str = "static"  # static | rolling_stats | ewma | rolling_quantile
    threshold_window: int = 1440      # окно в точках (сутки при шаге 1 мин)
    threshold_k_sigma: float = 3.0
    threshold_alpha: float = 0.05     # сглаживание EWMA
    threshold_min_periods: int = 60   # минимум точек для оценки статистики

    # --- детекция дрейфа (F-THR-03/04) ---
    drift_psi_threshold: float = 0.2
    drift_ks_alpha: float = 0.05
    drift_reference_tail: int = 1440  # точек эталона (сутки)
    drift_current_tail: int = 1440    # точек текущего окна (сутки)
    drift_min_points: int = 60

    # --- автопереобучение по дрейфу (F-RET-07, критерий приёмки 3) ---
    auto_retrain_on_drift: bool = False   # включается флагом TZ_AUTO_RETRAIN=1
    auto_retrain_days: int = 7
    auto_retrain_cooldown_min: int = 60   # не чаще одного раза в час

    # --- интеграция с внешними источниками (F-ING) ---
    prometheus_url: str = "http://localhost:9090"
    prometheus_timeout: float = 10.0
    prometheus_step_seconds: int = 60
    prometheus_bearer_token: str = ""
    prometheus_queries: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_PROMETHEUS_QUERIES)
    )
    metric_mapping: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_METRIC_MAPPING)
    )
    metric_scales: dict[str, float] = field(
        default_factory=lambda: dict(DEFAULT_METRIC_SCALES)
    )
    resample_freq: str = "1min"
    resample_gap_method: str = "interpolate"  # interpolate | ffill | zero
    resample_gap_limit: int = 5               # максимум минут подряд на интерполяцию
    otlp_endpoint: str = "/v1/metrics"
    otlp_max_points: int = 200_000

    # --- алертинг: каналы доставки (F-ALR-01) ---
    alerting_enabled: bool = False       # мастер-выключатель алертинга
    alert_http_timeout: float = 10.0     # таймаут Telegram/Webhook/SMTP, с
    telegram_bot_token: str = ""         # секрет: TZ_ALERT_TELEGRAM_TOKEN
    telegram_chat_id: str = ""           # TZ_ALERT_TELEGRAM_CHAT
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_username: str = ""
    smtp_password: str = ""              # секрет: TZ_ALERT_SMTP_PASSWORD
    smtp_use_tls: bool = True            # STARTTLS (игнорируется при use_ssl)
    smtp_use_ssl: bool = False           # неявный TLS, обычно порт 465
    smtp_sender: str = ""
    smtp_recipients: tuple[str, ...] = ()
    webhook_url: str = ""
    webhook_secret: str = ""             # HMAC-SHA256 подпись тела запроса

    # --- алертинг: нативные OS-уведомления (F-ALR-05) ---
    # Toast-канал десктоп-приложения: Windows (WinRT/PowerShell),
    # Linux (notify-send), macOS (osascript). В веб-режиме по умолчанию
    # выключен; desktop_app.py включает его при старте. ENV: TZ_ALERT_TOAST.
    alert_toast_enabled: bool = False

    # --- алертинг: cooldown-политика (F-ALR-02) ---
    # Повторные алерты по паре (service, anomaly_type) подавляются в течение
    # указанного числа минут; 0 — подавление выключено.
    alert_cooldown_minutes: int = 15

    # --- алертинг: правила маршрутизации (F-ALR-03) ---
    # Кортеж правил вида {"services": [...], "anomaly_types": [...],
    # "channels": [...], "enabled": true}. Пустые фильтры = любые значения,
    # пустой channels = все каналы; пустой alert_routes = без маршрутизации.
    # Переопределяется JSON-массивом в ENV TZ_ALERT_ROUTES.
    alert_routes: tuple[dict, ...] = ()
    # Журнал отправленных уведомлений (F-ALR-04), JSONL.
    alert_log_path: Path = field(
        default_factory=lambda: BASE_DIR / "reports" / "alerts_log.jsonl"
    )

    def ensure_dirs(self) -> None:
        for path in (self.data_dir, self.model_dir, self.report_dir):
            path.mkdir(parents=True, exist_ok=True)

    def as_dict(self) -> dict:
        data = asdict(self)
        data["hidden_dims"] = list(self.hidden_dims)
        for key in ("data_dir", "model_dir", "report_dir", "alert_log_path"):
            data[key] = str(getattr(self, key))
        return data
