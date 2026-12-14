"""Генератор синтетической телеметрии программной системы.

Моделируется работа одного микросервиса с минутным разрешением:
суточная и недельная сезонность, коррелированный шум и семь типов
искусственно внедряемых аномалий. Разметка (is_anomaly) предназначена
только для оценки качества — при обучении модель её не видит.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import FEATURES

ANOMALY_TYPES = [
    "latency_spike",
    "cpu_spike",
    "error_burst",
    "queue_backlog",
    "traffic_drop",
    "memory_leak",
    "disk_saturation",
]

DURATIONS = {  # (минимум, максимум) в минутах
    "latency_spike": (8, 25),
    "cpu_spike": (5, 18),
    "error_burst": (15, 45),
    "queue_backlog": (20, 60),
    "traffic_drop": (20, 60),
    "memory_leak": (180, 480),
    "disk_saturation": (15, 45),
}

TYPE_WEIGHTS = {
    "latency_spike": 1.0,
    "cpu_spike": 1.0,
    "error_burst": 1.0,
    "queue_backlog": 1.0,
    "traffic_drop": 1.0,
    "memory_leak": 0.4,
    "disk_saturation": 1.0,
}


def _ar1(n: int, phi: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """AR(1)-процесс: даёт плавный, автокоррелированный шум."""
    eps = rng.normal(0.0, sigma, n)
    out = np.empty(n)
    out[0] = eps[0]
    coef = np.sqrt(1.0 - phi**2)
    for i in range(1, n):
        out[i] = phi * out[i - 1] + coef * eps[i]
    return out


def generate_telemetry(
    days: int = 14,
    start: str = "2026-11-16",
    service: str = "orders-service",
    seed: int = 42,
) -> pd.DataFrame:
    """Возвращает DataFrame с телеметрией и разметкой аномалий."""
    rng = np.random.default_rng(seed)
    n = days * 1440
    index = pd.date_range(start, periods=n, freq="1min")

    hour = index.hour.to_numpy() + index.minute.to_numpy() / 60.0
    weekend = (index.day_of_week.to_numpy() >= 5).astype(float)
    daily = 0.30 + 0.70 * np.exp(-0.5 * ((hour - 14.0) / 5.5) ** 2)
    weekly = 1.0 + 0.04 * np.sin(2 * np.pi * np.arange(n) / (7 * 1440))
    load = daily * np.where(weekend > 0, 0.55, 1.0) * weekly

    a = _ar1(n, 0.65, 1.0, rng)
    b = _ar1(n, 0.75, 1.0, rng)
    c = _ar1(n, 0.60, 1.0, rng)
    d = _ar1(n, 0.70, 1.0, rng)
    e = _ar1(n, 0.55, 1.0, rng)
    f = _ar1(n, 0.65, 1.0, rng)
    g = _ar1(n, 0.60, 1.0, rng)
    h = _ar1(n, 0.70, 1.0, rng)
    i = _ar1(n, 0.50, 1.0, rng)
    j = _ar1(n, 0.60, 1.0, rng)

    request_rate = np.clip(170.0 * load * (1.0 + 0.12 * a) + 8.0, 5.0, None)
    cpu = np.clip(9.0 + 66.0 * (request_rate / 190.0) ** 0.85 + 3.5 * b, 1.0, 99.0)
    memory = np.clip(560.0 + 330.0 * load + 25.0 * c, 300.0, None)
    queue = np.clip(18.0 + 0.22 * (request_rate - 120.0) + 8.0 * d, 0.0, None)
    latency = np.clip(38.0 + 1.1 * queue + 0.16 * cpu + 6.0 * e, 5.0, None)
    error_rate = np.clip(0.18 + 0.015 * queue + 0.25 * f, 0.01, None)
    disk_io = np.clip(4.0 + 0.055 * request_rate + 1.2 * g, 0.5, None)
    gc_pause = np.clip(6.0 + 0.035 * cpu + 1.5 * h, 0.5, None)
    threads = np.clip(14.0 + 0.58 * cpu + 2.5 * i, 1.0, 100.0)
    network = np.clip(70.0 + 1.1 * request_rate + 25.0 * j, 10.0, None)

    data = {
        "timestamp": index,
        "service": service,
        "cpu_percent": cpu,
        "memory_mb": memory,
        "latency_p95_ms": latency,
        "request_rate_rps": request_rate,
        "error_rate_pct": error_rate,
        "queue_size": queue,
        "disk_io_mbs": disk_io,
        "gc_pause_ms": gc_pause,
        "thread_pool_busy_pct": threads,
        "network_kb_s": network,
    }
    df = pd.DataFrame(data)
    df["is_anomaly"] = 0
    df["anomaly_type"] = ""
    df["anomaly_id"] = -1

    # --- планирование аномалий ---
    n_anomalies = max(len(ANOMALY_TYPES), int(round(days * 1.7)))
    types = list(ANOMALY_TYPES)
    weights = np.array([TYPE_WEIGHTS[t] for t in types], dtype=float)
    weights /= weights.sum()

    # Каждый тип аномалии встречается хотя бы раз, остальные выбираются случайно.
    schedule = list(ANOMALY_TYPES)
    while len(schedule) < n_anomalies:
        schedule.append(str(rng.choice(types, p=weights)))
    rng.shuffle(schedule)

    placed: list[tuple[int, int, str]] = []
    margin = 45
    attempts = 0
    while len(placed) < n_anomalies and attempts < 5000:
        attempts += 1
        atype = schedule[len(placed)]
        lo, hi = DURATIONS[atype]
        duration = int(rng.integers(lo, hi + 1))
        start = int(rng.integers(60, n - duration - 60))
        end = start + duration
        if any(not (end + margin < s or start - margin > e) for s, e, _ in placed):
            continue
        placed.append((start, end, atype))

    placed.sort()
    for anomaly_id, (start, end, atype) in enumerate(placed, start=1):
        idx = df.index[start:end]
        length = end - start
        if atype == "latency_spike":
            factor = rng.uniform(3.0, 8.0)
            df.loc[idx, "latency_p95_ms"] *= factor * (0.75 + 0.5 * rng.random(length))
        elif atype == "cpu_spike":
            # Насыщение CPU: растут задержки, GC-паузы и занятость пула потоков
            df.loc[idx, "cpu_percent"] = rng.uniform(92.0, 100.0, length)
            df.loc[idx, "thread_pool_busy_pct"] = rng.uniform(85.0, 100.0, length)
            df.loc[idx, "gc_pause_ms"] *= rng.uniform(2.0, 3.5)
            df.loc[idx, "latency_p95_ms"] *= rng.uniform(1.2, 1.6)
            df.loc[idx, "error_rate_pct"] = np.maximum(
                df.loc[idx, "error_rate_pct"], rng.uniform(0.8, 2.5, length)
            )
        elif atype == "error_burst":
            df.loc[idx, "error_rate_pct"] = rng.uniform(10.0, 45.0, length)
        elif atype == "queue_backlog":
            df.loc[idx, "queue_size"] *= rng.uniform(5.0, 12.0)
            df.loc[idx, "latency_p95_ms"] *= 2.2
            df.loc[idx, "request_rate_rps"] *= 0.6
        elif atype == "traffic_drop":
            # При падении трафика растут задержки и доля ошибок (ретраи, таймауты)
            df.loc[idx, "request_rate_rps"] *= rng.uniform(0.15, 0.30)
            df.loc[idx, "cpu_percent"] *= 0.60
            df.loc[idx, "disk_io_mbs"] *= 0.50
            df.loc[idx, "network_kb_s"] *= 0.40
            df.loc[idx, "latency_p95_ms"] *= rng.uniform(1.5, 2.5)
            df.loc[idx, "error_rate_pct"] = rng.uniform(3.0, 12.0, length)
        elif atype == "memory_leak":
            ramp = np.linspace(0.0, rng.uniform(500.0, 900.0), length)
            df.loc[idx, "memory_mb"] += ramp + rng.normal(0, 8, length)
        elif atype == "disk_saturation":
            df.loc[idx, "disk_io_mbs"] *= rng.uniform(4.0, 8.0)
            df.loc[idx, "latency_p95_ms"] *= 1.5

        df.loc[idx, "is_anomaly"] = 1
        df.loc[idx, "anomaly_type"] = atype
        df.loc[idx, "anomaly_id"] = anomaly_id

    # Аккуратные значения для CSV
    for col in FEATURES:
        df[col] = df[col].round(3)

    return df[
        ["timestamp", "service", *FEATURES, "is_anomaly", "anomaly_type", "anomaly_id"]
    ]


def describe(df: pd.DataFrame) -> str:
    """Краткое текстовое описание сгенерированного набора данных."""
    total = len(df)
    anomalies = int(df["is_anomaly"].sum())
    lines = [
        f"Строк: {total}",
        f"Период: {df['timestamp'].min()} — {df['timestamp'].max()}",
        f"Аномальных точек: {anomalies} ({anomalies / total * 100:.2f}%)",
        "Аномалий по типам:",
    ]
    counts = df.loc[df["is_anomaly"] == 1, "anomaly_type"].value_counts()
    for atype, count in counts.items():
        lines.append(f"  - {atype}: {count}")
    return "\n".join(lines)
