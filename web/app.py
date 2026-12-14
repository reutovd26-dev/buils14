#!/usr/bin/env python3
"""Веб-дашборд системы обнаружения аномалий.

Запуск:
    python web/app.py
    python web/app.py --data data/telemetry.csv --port 5000

Приложение работает локально, анализирует CSV-файл с телеметрией и
предоставляет REST API для онлайн-проверки отдельных окон.
"""
from __future__ import annotations

import argparse
import io
import json
import socket
import sys
import threading
import time
import uuid
import webbrowser
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import numpy as np
import pandas as pd
from flask import (
    Flask,
    Response,
    abort,
    jsonify,
    render_template,
    request,
    send_from_directory,
)

from config import Config, apply_runtime_env
from src.alerting import (
    AlertLog,
    AlertManager,
    Router,
    apply_alert_env,
    build_channels,
)
from src.data import (
    ALL_FEATURES,
    FEATURES,
    TIME_FEATURES,
    add_time_features,
)
from src.detect import (
    compute_scores_with_features,
    load_model_bundle,
    select_threshold,
    top_features_labels,
)
from src.drift import detect_dataframe_drift
from src.interpret import explain_dataframe_point
from src.ingestion import (
    IngestError,
    OTLPCollector,
    OTLPFormatError,
    PrometheusClient,
    fetch_prometheus,
    finalize_frame,
    write_csv,
)
from src.metrics import adjusted_point_metrics, event_metrics, predicted_episodes
from src.openapi import register_openapi
from src.observability import (
    observe_inference,
    record_delivery,
    register_observability,
)
from src.retrain import RetrainConfig, load_history, run_retrain
from src.services import (
    DEFAULT_SERVICE,
    ensure_default_model,
    list_services,
    normalize_service,
    resolve_model,
    service_paths,
)

APP_VERSION = "1.0.0"

app = Flask(__name__, template_folder="templates")
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024
register_observability(app)  # NF-05: /metrics
register_openapi(app, APP_VERSION)  # NF-03: /api/openapi.json + /api/docs
STATE: dict = {}
STATE_LOCK = threading.RLock()
MODELS_DIR: Path = BASE_DIR / "models"
# F-MSV-02: fallback-модель models/default/ — старая раскладка
# models/model.pt мигрируется в models/default/ (идемпотентно,
# существующие файлы не перезаписываются).
ensure_default_model(MODELS_DIR)
MODEL_PATH: Path = MODELS_DIR / "model.pt"
REPORTS_DIR: Path = BASE_DIR / "reports"
_MODEL_BUNDLE: dict | None = None
# Кэш сервис-специфичных чекпоинтов (F-MSV-03): имя сервиса → bundle.
_SERVICE_MODELS: dict[str, dict] = {}
_SERVICE_MODELS_LOCK = threading.RLock()

CONFIG = Config()
apply_runtime_env(CONFIG)
apply_alert_env(CONFIG)
ALERT_LOG = AlertLog(CONFIG.alert_log_path)
ALERT_MANAGER = AlertManager(CONFIG, log=ALERT_LOG)
OTLP_COLLECTOR = OTLPCollector(max_points=CONFIG.otlp_max_points)
SOURCES_STATE: dict = {"last_ingest": None}
INGESTED_CSV: Path = CONFIG.data_dir / "telemetry_ingested.csv"

# Асинхронные задачи переобучения (F-RET-06)
RETRAIN_TASKS: dict[str, dict] = {}
RETRAIN_TASKS_LOCK = threading.RLock()
LAST_AUTO_RETRAIN: float = 0.0   # monotonic-время последнего авто-переобучения
AUTO_RETRAIN_STATE: dict = {
    "enabled": CONFIG.auto_retrain_on_drift,
    "days": CONFIG.auto_retrain_days,
}
AUTO_RETRAIN_LOCK = threading.RLock()

METRIC_LABELS = {
    "cpu_percent": "CPU, %",
    "memory_mb": "Память, МБ",
    "latency_p95_ms": "Latency p95, мс",
    "request_rate_rps": "Запросы, rps",
    "error_rate_pct": "Ошибки, %",
    "queue_size": "Очередь, шт.",
    "disk_io_mbs": "Диск I/O, МБ/с",
    "gc_pause_ms": "GC-паузы, мс",
    "thread_pool_busy_pct": "Занятость пула, %",
    "network_kb_s": "Сеть, КБ/с",
    "hour_sin": "Время суток (sin)",
    "hour_cos": "Время суток (cos)",
    "is_weekend": "Выходной",
}

QUALITY_IMAGES = [
    ("score_timeline", "Оценка аномальности во времени", "score_timeline.png"),
    ("roc_pr", "ROC- и PR-кривые", "roc_pr_curves.png"),
    ("confusion", "Матрица ошибок", "confusion_matrix.png"),
    ("distribution", "Распределение ошибок реконструкции", "score_distribution.png"),
    ("metric_timeline", "Ключевые метрики телеметрии", "metric_timeline.png"),
    ("training", "История обучения модели", "training_history.png"),
    ("threshold_comparison", "Статический и динамические пороги", "threshold_comparison.png"),
]


def _default_metrics() -> list[dict]:
    return [{"key": name, "label": METRIC_LABELS.get(name, name)} for name in FEATURES]


def _state_df() -> pd.DataFrame | None:
    """Снимок текущего DataFrame под блокировкой (защита от гонок STATE)."""
    with STATE_LOCK:
        return STATE.get("df")


def _summary_window(summary: dict | None = None) -> int:
    if summary is None:
        with STATE_LOCK:
            data = STATE.get("summary")
    else:
        data = summary
    try:
        window = int((data or {}).get("window", 30))
    except (TypeError, ValueError):
        window = 30
    return max(window, 1)


def _threshold() -> float | None:
    with STATE_LOCK:
        summary = STATE.get("summary") or {}
        df = STATE.get("df")
    value = summary.get("threshold")
    if value is None:
        if df is not None and "threshold" in df.columns:
            values = pd.to_numeric(df["threshold"], errors="coerce").dropna()
            if len(values):
                value = float(values.iloc[0])
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if np.isfinite(value) else None


def _get_model(service: str | None = None) -> dict:
    """Лениво загружает чекпоинт модели для онлайн-обнаружения.

    F-MSV-03: ``service`` выбирает модель ``models/{service}/model.pt``;
    при её отсутствии — fallback на default-модель (F-MSV-02). Без
    параметра поведение прежнее: MODEL_PATH (может быть переопределён
    через ``--model``), затем ``models/default/`` и старая раскладка.
    """
    global _MODEL_BUNDLE
    name = normalize_service(service)
    if name != DEFAULT_SERVICE:
        paths = service_paths(MODELS_DIR, name)
        if paths.has_checkpoint:
            with _SERVICE_MODELS_LOCK:
                bundle = _SERVICE_MODELS.get(name)
                if bundle is None:
                    bundle = load_model_bundle(paths.checkpoint)
                    _SERVICE_MODELS[name] = bundle
            return bundle
        # своей модели нет → fallback на default (F-MSV-02)
    if _MODEL_BUNDLE is None:
        path = MODEL_PATH
        if not path.exists():
            resolved = resolve_model(MODELS_DIR, None, kind="checkpoint")
            if resolved is None:
                raise FileNotFoundError(f"Файл модели не найден: {MODEL_PATH}")
            path = resolved.path
        _MODEL_BUNDLE = load_model_bundle(path)
    return _MODEL_BUNDLE


def prepare_telemetry(
    df: pd.DataFrame, summary: dict, labeled: bool
) -> pd.DataFrame:
    """Приводит столбцы к стандартному виду, при необходимости считает оценки."""
    df = df.sort_values("timestamp", kind="stable")
    # мультисервисные данные: уникальность по (timestamp, service), как в ingestion
    dedup = ["timestamp", "service"] if "service" in df.columns else ["timestamp"]
    df = df.drop_duplicates(dedup).reset_index(drop=True)
    if "is_anomaly" not in df.columns:
        df["is_anomaly"] = 0
    if "anomaly_type" not in df.columns:
        df["anomaly_type"] = ""
    if "anomaly_id" not in df.columns:
        df["anomaly_id"] = -1
    if "service" not in df.columns:
        df["service"] = "service-1"
    if "top_features" not in df.columns:
        df["top_features"] = ""

    if "score" not in df.columns:
        bundle = _get_model()
        df = add_time_features(df)
        scores, feature_errors = compute_scores_with_features(df, bundle)
        df["score"] = scores
        df["top_features"] = top_features_labels(
            feature_errors[:, : len(FEATURES)], FEATURES
        )
        labels = df["is_anomaly"].to_numpy(dtype=np.int64)
        threshold, method = select_threshold(scores, labels, mode="auto")
        stored_threshold = summary.get("threshold")
        if stored_threshold is not None:
            try:
                stored_threshold = float(stored_threshold)
            except (TypeError, ValueError):
                stored_threshold = None
        if stored_threshold is not None and np.isfinite(stored_threshold):
            threshold = stored_threshold
            method = str(summary.get("threshold_method", "manual"))
        df["threshold"] = threshold
        df["is_anomaly_pred"] = (
            np.isfinite(df["score"]) & (df["score"] >= threshold)
        ).astype(int)
        summary.setdefault("threshold", threshold)
        summary.setdefault("threshold_method", method)
        summary.setdefault("window", int(bundle["window"]))
        summary.setdefault("model_arch", bundle["arch"])
    else:
        df["score"] = pd.to_numeric(df["score"], errors="coerce")
        if "is_anomaly_pred" not in df.columns:
            try:
                threshold = float(summary.get("threshold"))
            except (TypeError, ValueError):
                threshold = None
            if threshold is None and "threshold" in df.columns:
                values = pd.to_numeric(df["threshold"], errors="coerce").dropna()
                threshold = float(values.iloc[0]) if len(values) else None
            df["is_anomaly_pred"] = (
                np.isfinite(df["score"]) & (df["score"] >= threshold)
            ).astype(int) if threshold is not None else 0

    if "is_anomaly_pred" not in df.columns:
        df["is_anomaly_pred"] = 0
    if "threshold" not in df.columns:
        df["threshold"] = float(summary.get("threshold", 0.0) or 0.0)
    return df


def _load_frame(path: str | Path) -> tuple[pd.DataFrame, dict, bool]:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    labeled = "is_anomaly" in df.columns
    summary: dict = {}
    summary_path = Path(path).parent / "summary.json"
    if summary_path.exists():
        try:
            with open(summary_path, encoding="utf-8") as handle:
                summary = json.load(handle)
        except (OSError, json.JSONDecodeError):
            summary = {}
    df = prepare_telemetry(df, summary, labeled)
    return df, summary, labeled


def load_data(path: str | Path) -> None:
    df, summary, labeled = _load_frame(path)
    with STATE_LOCK:
        STATE["df"] = df
        STATE["summary"] = summary
        STATE["labeled"] = labeled
        STATE["source"] = Path(path).name
        STATE["metrics"] = _default_metrics()


def _metrics(df: pd.DataFrame) -> dict:
    window = _summary_window()
    part = df
    if "split" in df.columns and (df["split"] == "test").any():
        part = df[df["split"] == "test"]
    part = part.dropna(subset=["score"])
    if part.empty:
        return {}
    if not STATE.get("labeled", True):
        return {
            "labeled": False,
            "points": int(len(part)),
            "predicted_anomalies": int(part["is_anomaly_pred"].sum()),
            "episodes": len(predicted_episodes(part)),
        }
    adjusted = adjusted_point_metrics(part, window)
    events = event_metrics(part, window)
    return {
        **adjusted,
        "labeled": True,
        "points": int(len(part)),
        "true_anomalies": int(part["is_anomaly"].sum()),
        "predicted_anomalies": int(part["is_anomaly_pred"].sum()),
        "false_positives": adjusted.get("fp", 0),
        "detected_events": events["detected_events"],
        "total_events": events["total_events"],
        "false_alarm_episodes": events["false_alarm_episodes"],
    }


def _downsample(df: pd.DataFrame, limit: int) -> pd.DataFrame:
    if len(df) <= limit:
        return df
    step = max(1, len(df) // limit)
    base = df.iloc[::step]
    hot = df[(df["is_anomaly_pred"] == 1) | (df["is_anomaly"] == 1)]
    out = pd.concat([base, hot]).drop_duplicates(subset=["timestamp"])
    return out.sort_values("timestamp")


@app.get("/")
def index():
    return render_template(
        "index.html",
        metrics=STATE.get("metrics") or _default_metrics(),
        feature_labels=METRIC_LABELS,
        app_version=APP_VERSION,
        prometheus_url=CONFIG.prometheus_url,
        otlp_endpoint=CONFIG.otlp_endpoint,
    )


@app.get("/api/health")
def api_health():
    return jsonify(
        {
            "status": "ok",
            "app": "anomaly-detector",
            "version": APP_VERSION,
            "data_loaded": STATE.get("df") is not None,
            "model_available": MODEL_PATH.exists(),
            "labeled": bool(STATE.get("labeled", False)),
            "source": STATE.get("source", ""),
        }
    )


@app.post("/api/detect")
def api_detect():
    """Онлайн-обнаружение: принимает JSON с новыми точками телеметрии.

    Формат запроса: ``{"rows": [{"timestamp": "...", "cpu_percent": ..., ...}]}``.
    Возвращает ошибку реконструкции и флаг аномальности для каждой точки.
    """
    payload = request.get_json(silent=True) or {}
    rows = payload.get("rows") or payload.get("data")
    if not isinstance(rows, list) or not rows:
        return jsonify({"error": "Ожидается JSON вида {\"rows\": [...]}"}), 400

    # F-MSV-03: параметр service → роутинг на модель сервиса (fallback default).
    service = payload.get("service") or request.args.get("service")
    try:
        service_name = normalize_service(service)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    try:
        bundle = _get_model(service_name)
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    fallback = (
        service_name != DEFAULT_SERVICE
        and not service_paths(MODELS_DIR, service_name).has_checkpoint
    )
    window = int(bundle["window"])

    try:
        df = pd.DataFrame(rows)
        missing = {"timestamp", *FEATURES} - set(df.columns)
        if missing:
            return jsonify({"error": "Нет столбцов: " + ", ".join(sorted(missing))}), 400
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp", kind="stable")
        dedup = ["timestamp", "service"] if "service" in df.columns else ["timestamp"]
        df = df.drop_duplicates(dedup).reset_index(drop=True)
        if len(df) < window:
            return (
                jsonify(
                    {
                        "error": (
                            f"Нужно не менее {window} последовательных точек, "
                            f"получено {len(df)}"
                        )
                    }
                ),
                400,
            )
        df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce")
        df[FEATURES] = df[FEATURES].ffill().bfill()
        df = add_time_features(df)
        started = time.perf_counter()
        scores, feature_errors = compute_scores_with_features(df, bundle)
        last_score = float(scores[-1]) if len(scores) and np.isfinite(scores[-1]) else None
        observe_inference(time.perf_counter() - started, last_score, service_name)
        top = top_features_labels(feature_errors[:, : len(FEATURES)], FEATURES)
    except Exception as exc:  # noqa: BLE001 - возвращаем понятную ошибку клиенту
        return jsonify({"error": f"Не удалось обработать данные: {exc}"}), 400

    threshold = _threshold()
    points = []
    for i, row in enumerate(df.itertuples(index=False)):
        score = None if not np.isfinite(scores[i]) else float(scores[i])
        points.append(
            {
                "t": row.timestamp.isoformat(),
                "s": score,
                "p": int(
                    score is not None and threshold is not None and score >= threshold
                ),
                "f": top[i],
            }
        )
    alerts = _dispatch_point_alerts(df, points, threshold, service=service_name)
    return jsonify(
        {
            "points": points,
            "threshold": threshold,
            "window": window,
            "features": FEATURES,
            "alerts": alerts,
            "service": service_name,
            "model_service": DEFAULT_SERVICE if fallback else service_name,
            "fallback": fallback,
        }
    )


def _request_service() -> str | None:
    """F-MSV-04: фильтр по сервису из query-параметра ``service``.

    Пустое значение или ``all`` — без фильтрации (все сервисы).
    """
    value = (request.args.get("service") or "").strip()
    return None if value in ("", "all") else value


def _filter_service(df: pd.DataFrame, service: str | None) -> pd.DataFrame:
    """Строки указанного сервиса; без фильтра/столбца service — весь df."""
    if service is None or "service" not in df.columns:
        return df
    return df[df["service"].astype(str) == service]


@app.get("/api/services")
def api_services():
    """F-MSV-04: сервисы в загруженных данных + реестр моделей для селектора."""
    registry = [item["service"] for item in list_services(MODELS_DIR)]
    df = _state_df()
    if df is None or "service" not in df.columns:
        return jsonify({"loaded": df is not None, "services": [], "registry": registry})
    services = [
        {
            "name": str(name),
            "points": int(len(part)),
            "predicted_anomalies": int(part["is_anomaly_pred"].sum())
            if "is_anomaly_pred" in part.columns
            else 0,
        }
        for name, part in df.groupby(df["service"].astype(str), sort=True)
    ]
    return jsonify({"loaded": True, "services": services, "registry": registry})


@app.get("/api/summary")
def api_summary():
    df = _state_df()
    if df is None:
        return jsonify({"loaded": False, "app": "anomaly-detector", "version": APP_VERSION})
    service = _request_service()
    df = _filter_service(df, service)
    metrics = _metrics(df) or {"points": int(len(df))}
    summary = STATE.get("summary", {})
    return jsonify(
        {
            **metrics,
            "loaded": True,
            "labeled": bool(STATE.get("labeled", False)),
            "source": STATE.get("source", ""),
            "threshold": _threshold(),
            "threshold_method": summary.get("threshold_method"),
            "model_arch": summary.get("model_arch"),
            "window": _summary_window(),
            "period": None
            if df.empty
            else [
                df["timestamp"].min().isoformat(),
                df["timestamp"].max().isoformat(),
            ],
            "service": service
            if service is not None
            else (str(df["service"].iloc[0]) if "service" in df else ""),
            "service_filter": service,
        }
    )


@app.get("/api/series")
def api_series():
    df = _state_df()
    if df is None:
        return jsonify({"loaded": False, "points": [], "threshold": None})

    service = _request_service()
    df = _filter_service(df, service)
    metric = request.args.get("metric", "cpu_percent")
    if metric not in FEATURES:
        metric = "cpu_percent"
    range_key = request.args.get("range", "all")
    part = df
    start = request.args.get("start")
    end = request.args.get("end")
    if start and end:
        try:
            start_ts = pd.to_datetime(start)
            end_ts = pd.to_datetime(end)
            part = df[(df["timestamp"] >= start_ts) & (df["timestamp"] <= end_ts)]
        except (TypeError, ValueError):
            part = df
    elif range_key in ("24h", "72h"):
        hours = 24 if range_key == "24h" else 72
        cutoff = df["timestamp"].max() - pd.Timedelta(hours=hours)
        part = df[df["timestamp"] >= cutoff]

    limit = min(max(int(request.args.get("limit", 1500)), 100), 5000)
    part = _downsample(part, limit)

    points = [
        {
            "t": row.timestamp.isoformat(),
            "v": None
            if pd.isna(getattr(row, metric))
            else round(float(getattr(row, metric)), 3),
            "s": None if pd.isna(row.score) else float(row.score),
            "p": int(row.is_anomaly_pred),
            "y": int(row.is_anomaly),
        }
        for row in part.itertuples(index=False)
    ]
    return jsonify(
        {
            "loaded": True,
            "metric": metric,
            "label": METRIC_LABELS.get(metric, metric),
            "range": range_key,
            "service": service,
            "points": points,
            "threshold": _threshold(),
        }
    )


@app.get("/api/anomalies")
def api_anomalies():
    df = _state_df()
    if df is None:
        return jsonify({"loaded": False, "events": [], "total": 0})

    service = _request_service()
    df = _filter_service(df, service)
    episodes = predicted_episodes(df, gap_minutes=5, min_points=3)
    events: list[dict] = []
    for episode in episodes:
        window = df[(df["timestamp"] >= episode["start"]) & (df["timestamp"] <= episode["end"])]
        true_types = window.loc[window["is_anomaly"] == 1, "anomaly_type"]
        type_str = str(true_types.mode().iloc[0]) if len(true_types) else ""
        top_features = ""
        if "top_features" in window.columns:
            non_empty = window["top_features"].dropna().astype(str)
            non_empty = non_empty[non_empty.str.strip() != ""]
            if len(non_empty):
                top_features = str(non_empty.mode().iloc[0])
        scores = window["score"]
        max_t = (
            window.loc[scores.idxmax(), "timestamp"]
            if scores.notna().any()
            else episode["end"]
        )
        events.append(
            {
                "start": episode["start"].isoformat(),
                "end": episode["end"].isoformat(),
                "duration_min": round(
                    (episode["end"] - episode["start"]).total_seconds() / 60.0, 1
                ),
                "max_score": round(float(episode["max_score"]), 6),
                "max_score_t": max_t.isoformat(),
                "points": int(episode["points"]),
                "true_type": type_str,
                "top_features": top_features,
                "confirmed": bool(type_str) if STATE.get("labeled") else None,
            }
        )
    events.sort(key=lambda item: item["max_score"], reverse=True)
    return jsonify(
        {"loaded": True, "events": events[:100], "total": len(events), "service": service}
    )


@app.get("/api/explain")
def api_explain():
    """F-INT-03: объяснение точки — heatmap вкладов, counterfactual, recon.

    Параметры: t (ISO-время точки), service (фильтр + роутинг модели,
    F-MSV-03/04), top_k (1..число признаков).
    """
    df = _state_df()
    if df is None:
        return jsonify({"error": "Данные не загружены"}), 400
    service = _request_service()
    if service is not None:
        try:
            normalize_service(service)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
    df = _filter_service(df, service)
    stamp = request.args.get("t") or request.args.get("timestamp")
    if not stamp:
        return jsonify({"error": "Укажите параметр t — ISO-время точки"}), 400
    try:
        ts = pd.to_datetime(stamp)
    except (TypeError, ValueError):
        return jsonify({"error": f"Некорректное время: {stamp}"}), 400
    mask = (df["timestamp"] == ts).to_numpy()
    if not mask.any():
        return jsonify({"error": f"Точка {stamp} не найдена в данных"}), 404
    # позиционный индекс: после фильтра по сервису метки df не сплошные
    end_index = int(mask.argmax())
    try:
        top_k = int(request.args.get("top_k", 3))
    except (TypeError, ValueError):
        top_k = 3
    top_k = min(max(top_k, 1), len(FEATURES))
    try:
        bundle = _get_model(service)
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    window = int(bundle["window"])
    if end_index < window - 1:
        return jsonify(
            {"error": f"Точка слишком ранняя: окно модели — {window} точек"}
        ), 400
    if any(name not in df.columns for name in ALL_FEATURES):
        df = add_time_features(df)
    explanation = explain_dataframe_point(df, bundle, end_index, top_k=top_k)
    fallback = (
        service is not None
        and service != DEFAULT_SERVICE
        and not service_paths(MODELS_DIR, service).has_checkpoint
    )
    return jsonify(
        {
            **explanation,
            "service": service,
            "model_service": DEFAULT_SERVICE if fallback else (service or DEFAULT_SERVICE),
            "fallback": bool(fallback),
        }
    )


@app.get("/api/quality")
def api_quality():
    """Метрики и графики, сформированные скриптом evaluate.py."""
    metrics_path = REPORTS_DIR / "metrics.json"
    if not metrics_path.exists():
        return jsonify(
            {
                "available": False,
                "reason": "Отчёт ещё не сформирован. Выполните python evaluate.py.",
            }
        )
    try:
        with open(metrics_path, encoding="utf-8") as handle:
            metrics = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        return jsonify({"available": False, "reason": f"Не удалось прочитать metrics.json: {exc}"})

    images = [
        {"key": key, "title": title, "url": f"/reports/{filename}"}
        for key, title, filename in QUALITY_IMAGES
        if (REPORTS_DIR / filename).exists()
    ]
    return jsonify(
        {
            "available": True,
            "metrics": metrics,
            "images": images,
            "report_url": "/reports/report.md"
            if (REPORTS_DIR / "report.md").exists()
            else None,
        }
    )


@app.get("/api/sample")
def api_sample():
    """Возвращает последние точки текущего ряда для онлайн-проверки."""
    df = _state_df()
    if df is None:
        return jsonify({"error": "Данные не загружены"}), 400
    try:
        n = int(request.args.get("n", 60))
    except (TypeError, ValueError):
        n = 60
    service = _request_service()
    df = _filter_service(df, service)
    if df.empty:
        return jsonify({"error": f"Нет данных для сервиса «{service}»"}), 400
    window = _summary_window()
    n = min(max(n, window), 500)
    part = df.tail(n)
    rows = []
    for row in part[["timestamp", *FEATURES]].itertuples(index=False):
        item = {"timestamp": row.timestamp.strftime("%Y-%m-%dT%H:%M:%S")}
        for name in FEATURES:
            value = getattr(row, name)
            item[name] = None if pd.isna(value) else float(value)
        rows.append(item)
    return jsonify({"rows": rows, "window": window, "service": service})


@app.post("/api/load")
def api_load():
    """Загружает CSV с телеметрией пользователя и анализирует его моделью.

    Принимает multipart-форму с полем ``file``. Обязательные столбцы:
    ``timestamp`` и признаки телеметрии. Разметка ``is_anomaly`` необязательна.
    """
    file = request.files.get("file")
    if file is None or not file.filename:
        return jsonify({"error": "Выберите CSV-файл"}), 400
    if not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Ожидается файл .csv"}), 400
    try:
        df = pd.read_csv(file)
    except Exception as exc:  # noqa: BLE001 - причина нужна пользователю
        return jsonify({"error": f"Не удалось прочитать CSV: {exc}"}), 400
    if "timestamp" not in df.columns:
        return jsonify({"error": "В CSV нет столбца timestamp"}), 400
    missing = set(FEATURES) - set(df.columns)
    if missing:
        return jsonify({"error": "Нет столбцов: " + ", ".join(sorted(missing))}), 400
    if "score" not in df.columns and not MODEL_PATH.exists():
        return jsonify({"error": f"Модель не найдена: {MODEL_PATH}"}), 503

    labeled = "is_anomaly" in df.columns
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    present = [name for name in FEATURES if name in df.columns]
    df[present] = df[present].apply(pd.to_numeric, errors="coerce")
    na_before = int(df[present].isna().sum().sum())
    df[present] = df[present].ffill().bfill()
    warnings_list: list[str] = []
    if na_before:
        warnings_list.append(f"Заполнено пропусков: {na_before} (ffill/bfill)")
    diffs = df["timestamp"].sort_values().diff().dropna()
    if len(diffs) and diffs.median() != pd.Timedelta(minutes=1):
        warnings_list.append("Шаг времени отличается от 1 минуты; оценки могут быть неточными")
    if labeled:
        df["is_anomaly"] = (
            pd.to_numeric(df["is_anomaly"], errors="coerce").fillna(0).astype(int)
        )
    window = _summary_window()
    if "score" not in df.columns:
        try:
            window = int(_get_model()["window"])
        except (FileNotFoundError, KeyError):
            window = 30
    if len(df) < window:
        return (
            jsonify(
                {
                    "error": (
                        f"Слишком мало строк: нужно не менее {window} "
                        "последовательных точек"
                    )
                }
            ),
            400,
        )

    summary: dict = {}
    try:
        df = prepare_telemetry(df, summary, labeled)
    except Exception as exc:  # noqa: BLE001 - причина нужна пользователю
        return jsonify({"error": f"Не удалось проанализировать данные: {exc}"}), 400
    with STATE_LOCK:
        STATE["df"] = df
        STATE["summary"] = summary
        STATE["labeled"] = labeled
        STATE["source"] = file.filename
        STATE["metrics"] = _default_metrics()
    return jsonify(
        {
            "points": int(len(df)),
            "labeled": labeled,
            "source": file.filename,
            "threshold": summary.get("threshold"),
            "predicted_anomalies": int(df["is_anomaly_pred"].sum()),
            "warnings": warnings_list,
        }
    )


@app.post("/api/threshold")
def api_threshold():
    """Изменяет порог аномальности и пересчитывает срабатывания."""
    df = _state_df()
    if df is None:
        return jsonify({"error": "Данные не загружены"}), 500
    payload = request.get_json(silent=True) or {}
    try:
        value = float(payload.get("value"))
    except (TypeError, ValueError):
        return jsonify({"error": "Укажите числовой порог"}), 400
    if not np.isfinite(value) or value < 0:
        return jsonify({"error": "Порог должен быть неотрицательным числом"}), 400
    with STATE_LOCK:
        summary = STATE.setdefault("summary", {})
        summary["threshold"] = value
        summary["threshold_method"] = "manual"
        df = df.copy()
        df["threshold"] = value
        df["is_anomaly_pred"] = (
            np.isfinite(df["score"]) & (df["score"] >= value)
        ).astype(int)
        STATE["df"] = df
    return jsonify(
        {
            "threshold": value,
            "predicted_anomalies": int(df["is_anomaly_pred"].sum()),
        }
    )


def _csv_safe(value):
    """Нейтрализует формульные префиксы CSV-инъекций (=, +, -, @) в строковых ячейках."""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@"):
        return "'" + value
    return value


@app.get("/api/export")
def api_export():
    """Отдаёт текущие результаты обнаружения в формате CSV."""
    df = _state_df()
    if df is None:
        return jsonify({"error": "Данные не загружены"}), 500
    df = _filter_service(df, _request_service())
    columns = [
        column
        for column in (
            "timestamp",
            "service",
            *FEATURES,
            *TIME_FEATURES,
            "score",
            "is_anomaly",
            "is_anomaly_pred",
            "threshold",
            "split",
            "anomaly_type",
            "anomaly_id",
            "top_features",
        )
        if column in df.columns
    ]
    out = df[columns].copy()
    for col in ("service", "anomaly_type", "top_features"):
        if col in out.columns:
            out[col] = out[col].map(_csv_safe)
    buf = io.StringIO()
    out.to_csv(buf, index=False)
    stem = Path(str(STATE.get("source", "data.csv"))).stem
    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f'attachment; filename="detections_{stem}.csv"'},
    )


# ---------------------------------------------------------------------------
# Алертинг: настройки, тестовая отправка и журнал (F-ALR-01..04)
# ---------------------------------------------------------------------------


def _alert_from_row(row, threshold: float | None, message: str = "") -> dict:
    """Собрать событие алерта из строки DataFrame."""
    service = row.get("service") if hasattr(row, "get") else None
    if service is None or (isinstance(service, float) and not np.isfinite(service)):
        service = "default"
    service = str(service).strip() or "default"
    anomaly_type = row.get("anomaly_type") if hasattr(row, "get") else None
    if anomaly_type is None or (isinstance(anomaly_type, float) and not np.isfinite(anomaly_type)):
        anomaly_type = "reconstruction"
    anomaly_type = str(anomaly_type).strip() or "reconstruction"
    top = row.get("top_features") if hasattr(row, "get") else ""
    top_features = [name for name in str(top or "").split(";") if name]
    score = row.get("score") if hasattr(row, "get") else None
    return {
        "service": service,
        "anomaly_type": anomaly_type,
        "timestamp": str(row.get("timestamp", "")),
        "score": None if score is None or not np.isfinite(score) else float(score),
        "threshold": threshold,
        "top_features": top_features,
        "message": message,
        "source": "detect",
    }


def _dispatch_point_alerts(
    df: pd.DataFrame,
    points: list[dict],
    threshold: float | None,
    service: str | None = None,
) -> dict:
    """Отправить алерты по последней точке каждого аномального эпизода.

    Возвращает сводку ``{dispatched, sent, suppressed, failed, skipped}``.
    ``service`` (F-MSV-03) — сервис из параметра запроса: подставляется
    в событие, если в строках телеметрии столбца service нет.
    """
    summary = {"dispatched": 0, "sent": 0, "suppressed": 0, "failed": 0, "skipped": 0}
    if not points:
        return summary
    episode_ends = [
        i
        for i, point in enumerate(points)
        if point.get("p") and (i == len(points) - 1 or not points[i + 1].get("p"))
    ]
    if not episode_ends:
        return summary
    for index in episode_ends:
        if index >= len(df):
            summary["skipped"] += 1
            continue
        alert = _alert_from_row(
            df.iloc[index],
            threshold,
            message="Онлайн-детекция: ошибка реконструкции превысила порог",
        )
        if service is not None and "service" not in df.columns:
            alert["service"] = service
        # В онлайн-режиме df не содержит столбцов score/top_features —
        # берём их из рассчитанной точки детекции.
        if alert["score"] is None:
            alert["score"] = points[index].get("s")
        if not alert["top_features"]:
            raw = points[index].get("f") or ""
            if isinstance(raw, (list, tuple)):
                alert["top_features"] = list(raw)
            else:
                alert["top_features"] = [name for name in str(raw).split(";") if name]
        delivery = ALERT_MANAGER.dispatch(alert)
        record_delivery(delivery)
        summary["dispatched"] += 1
        if delivery.suppressed:
            summary["suppressed"] += 1
        elif delivery.ok:
            summary["sent"] += 1
        else:
            summary["failed"] += 1
    return summary


@app.get("/api/alerts")
def api_alerts():
    """Настройки алертинга, состояние cooldown и журнал отправок (F-ALR-04)."""
    try:
        limit = int(request.args.get("limit", 100))
    except (TypeError, ValueError):
        limit = 100
    snapshot = ALERT_MANAGER.snapshot()
    return jsonify(
        {
            **snapshot,
            "log": ALERT_LOG.entries(limit=max(1, min(limit, 1000))),
            "stats": ALERT_LOG.stats(),
            "secrets_from_env": "TZ_ALERT_*",
        }
    )


@app.post("/api/alerts/config")
def api_alerts_config():
    """Сохранить настройки алертинга из дашборда."""
    payload = request.get_json(silent=True) or {}
    if "enabled" in payload:
        CONFIG.alerting_enabled = bool(payload["enabled"])
    if "cooldown_minutes" in payload:
        try:
            minutes = int(payload["cooldown_minutes"])
        except (TypeError, ValueError):
            return jsonify({"error": "cooldown_minutes должен быть целым числом"}), 400
        if not 0 <= minutes <= 24 * 60:
            return jsonify({"error": "cooldown_minutes должен быть в диапазоне 0..1440"}), 400
        CONFIG.alert_cooldown_minutes = minutes
        ALERT_MANAGER.cooldown.ttl_seconds = float(minutes) * 60.0
    if "routes" in payload:
        routes = payload["routes"]
        if not isinstance(routes, list):
            return jsonify({"error": "routes должен быть массивом правил"}), 400
        try:
            router = Router.from_list(routes)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        CONFIG.alert_routes = tuple(routes)
        ALERT_MANAGER.router = router
    ALERT_MANAGER.channels = build_channels(CONFIG)
    return jsonify(ALERT_MANAGER.snapshot())


@app.post("/api/alerts/test")
def api_alerts_test():
    """Отправить тестовое уведомление во все каналы (F-ALR-04)."""
    alert = {
        "service": "dashboard",
        "anomaly_type": "test",
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "score": 0.0,
        "threshold": _threshold(),
        "top_features": [],
        "message": "Тестовое уведомление из дашборда",
        "test": True,
        "source": "test",
    }
    delivery = ALERT_MANAGER.dispatch(alert, force=True)
    return jsonify(delivery.as_dict())


@app.post("/api/alerts/clear")
def api_alerts_clear():
    """Очистить журнал уведомлений."""
    ALERT_LOG.clear()
    return jsonify({"ok": True, "stats": ALERT_LOG.stats()})


# ---------------------------------------------------------------------------
# Источники данных: Prometheus и OpenTelemetry (F-ING-01..06)
# ---------------------------------------------------------------------------


def _sources_payload() -> dict:
    return {
        "prometheus": {
            "url": CONFIG.prometheus_url,
            "step_seconds": CONFIG.prometheus_step_seconds,
            "timeout": CONFIG.prometheus_timeout,
            "queries": CONFIG.prometheus_queries,
            "mapping_size": len(CONFIG.metric_mapping),
        },
        "otlp": {
            "endpoint": CONFIG.otlp_endpoint,
            "content_type": "application/json (OTLP/HTTP JSON)",
            **OTLP_COLLECTOR.stats(),
        },
        "resample": {
            "freq": CONFIG.resample_freq,
            "method": CONFIG.resample_gap_method,
            "gap_limit": CONFIG.resample_gap_limit,
        },
        "ingested_csv": str(INGESTED_CSV),
        "last_ingest": SOURCES_STATE.get("last_ingest"),
    }


@app.get("/api/sources")
def api_sources():
    """Конфигурация источников и состояние OTLP-приёмника."""
    return jsonify(_sources_payload())


@app.post("/api/sources/test")
def api_sources_test():
    """Тест подключения к Prometheus (F-ING-06)."""
    payload = request.get_json(silent=True) or {}
    source = str(payload.get("source", "prometheus")).lower()
    if source == "otlp":
        stats = OTLP_COLLECTOR.stats()
        return jsonify(
            {
                "ok": True,
                "source": "otlp",
                "endpoint": CONFIG.otlp_endpoint,
                "message": "OTLP/HTTP JSON приёмник активен",
                **stats,
            }
        )
    if source != "prometheus":
        return jsonify({"error": f"Неизвестный источник: {source}"}), 400
    url = str(payload.get("url") or CONFIG.prometheus_url)
    timeout = payload.get("timeout") or CONFIG.prometheus_timeout
    try:
        timeout = float(timeout)
    except (TypeError, ValueError):
        timeout = CONFIG.prometheus_timeout
    client = PrometheusClient(url, timeout=timeout)
    result = client.test_connection()
    result["source"] = "prometheus"
    return jsonify(result), (200 if result.get("ok") else 502)


def _save_and_load(frame, filename: str) -> dict:
    """Сохраняет принятый ряд в CSV и пытается показать его в дашборде."""
    target = CONFIG.data_dir / filename
    written = write_csv(frame, target, append=False)
    loaded = False
    warning = None
    try:
        load_data(target)
        loaded = True
    except Exception as exc:  # noqa: BLE001 - причина показывается пользователю
        warning = f"CSV сохранён, но не загружен в дашборд: {exc}"
    info = {
        "csv": str(target),
        "written": written,
        "loaded": loaded,
        "warning": warning,
        "generated_at": pd.Timestamp.now().isoformat(timespec="seconds"),
    }
    SOURCES_STATE["last_ingest"] = info
    return info


@app.post("/api/sources/ingest")
def api_sources_ingest():
    """Снимает данные из Prometheus и загружает их в дашборд."""
    payload = request.get_json(silent=True) or {}
    if str(payload.get("source", "prometheus")).lower() != "prometheus":
        return jsonify({"error": "Поддерживается только source=prometheus"}), 400
    cfg = Config()
    if payload.get("url"):
        cfg.prometheus_url = str(payload["url"])
    try:
        frame, report = fetch_prometheus(
            cfg,
            start=payload.get("start") or "-1h",
            end=payload.get("end") or "now",
            step=payload.get("step"),
            service=payload.get("service") or None,
            allow_missing=bool(payload.get("allow_missing", False)),
        )
    except (IngestError, ValueError) as exc:
        return jsonify({"error": str(exc)}), 502
    info = _save_and_load(frame, "telemetry_ingested.csv")
    return jsonify({"ok": True, "report": report, "output": info})


@app.post("/api/sources/otlp/apply")
def api_sources_otlp_apply():
    """Преобразует накопленные OTLP-точки в ряд и загружает в дашборд."""
    payload = request.get_json(silent=True) or {}
    try:
        wide, mapping_report = OTLP_COLLECTOR.to_wide(
            mapping=CONFIG.metric_mapping, scales=CONFIG.metric_scales
        )
        if wide.empty:
            return jsonify({"error": "OTLP-приёмник ещё не получал известных метрик"}), 400
        frame, meta = finalize_frame(
            CONFIG,
            wide,
            service=payload.get("service") or None,
            allow_missing=bool(payload.get("allow_missing", False)),
        )
    except IngestError as exc:
        return jsonify({"error": str(exc)}), 400
    info = _save_and_load(frame, "telemetry_otlp.csv")
    if payload.get("clear"):
        OTLP_COLLECTOR.clear()
    return jsonify(
        {
            "ok": True,
            "rows": int(len(frame)),
            "mapping": mapping_report,
            "resample": meta,
            "output": info,
        }
    )


@app.post("/v1/metrics")
def otlp_receiver():
    """Приёмник OTLP/HTTP JSON (F-ING-02).

    Принимает ``ExportMetricsServiceRequest`` в JSON-кодировке и складывает
    точки в буфер. Для protobuf-кодировки вернётся 415 с пояснением.
    """
    content_type = (request.content_type or "").lower()
    raw = request.get_data(cache=False)
    if "protobuf" in content_type:
        return (
            jsonify(
                {
                    "error": "Поддерживается OTLP/HTTP JSON. "
                    "Настройте экспортёр: OTEL_EXPORTER_OTLP_PROTOCOL=http/json"
                }
            ),
            415,
        )
    try:
        report = OTLP_COLLECTOR.add_payload(
            raw, mapping=CONFIG.metric_mapping, scales=CONFIG.metric_scales
        )
    except OTLPFormatError as exc:
        return jsonify({"error": str(exc)}), 400
    return jsonify({"partialSuccess": {}, "received": report["datapoints"]})


@app.get("/v1/metrics")
def otlp_info():
    return jsonify(
        {
            "protocol": "OTLP/HTTP JSON",
            "endpoint": CONFIG.otlp_endpoint,
            "content_type": "application/json",
            **OTLP_COLLECTOR.stats(),
        }
    )


def _maybe_auto_retrain(drift: dict) -> dict | None:
    """Запускает переобучение по дрейфу с учётом cooldown (F-RET-07).

    Условия: режим включён, дрейф обнаружен, severity medium/high,
    с прошлого запуска прошёл cooldown и нет активной задачи.
    """
    global LAST_AUTO_RETRAIN
    with AUTO_RETRAIN_LOCK:
        if not AUTO_RETRAIN_STATE.get("enabled"):
            return None
        if not drift.get("drift_detected"):
            return None
        if str(drift.get("severity", "")).lower() not in ("medium", "high"):
            return None
        now = time.monotonic()
        cooldown = float(CONFIG.auto_retrain_cooldown_min) * 60.0
        if LAST_AUTO_RETRAIN and now - LAST_AUTO_RETRAIN < cooldown:
            return None
        with RETRAIN_TASKS_LOCK:
            active = any(
                task.get("status") in ("queued", "running")
                for task in RETRAIN_TASKS.values()
            )
        if active:
            return None
        LAST_AUTO_RETRAIN = now
        task = _create_retrain_task(
            int(AUTO_RETRAIN_STATE.get("days", 7)),
            0.2,
            0.01,
            trigger="drift",
        )
    return {"task_id": task["task_id"], "status": "queued", "trigger": "drift"}


@app.get("/api/retrain/auto")
def api_retrain_auto_get():
    """Текущий режим автопереобучения по дрейфу."""
    with AUTO_RETRAIN_LOCK:
        state = dict(AUTO_RETRAIN_STATE)
    return jsonify(
        {
            **state,
            "cooldown_min": CONFIG.auto_retrain_cooldown_min,
            "last_auto_retrain": LAST_AUTO_RETRAIN or None,
        }
    )


@app.post("/api/retrain/auto")
def api_retrain_auto_set():
    """Включает/выключает автопереобучение при дрейфе."""
    payload = request.get_json(silent=True) or {}
    with AUTO_RETRAIN_LOCK:
        if "enabled" in payload:
            AUTO_RETRAIN_STATE["enabled"] = bool(payload["enabled"])
        if "days" in payload:
            try:
                days = int(payload["days"])
            except (TypeError, ValueError):
                return jsonify({"error": "days должен быть целым числом"}), 400
            if not 1 <= days <= 365:
                return jsonify({"error": "days должен быть в диапазоне 1..365"}), 400
            AUTO_RETRAIN_STATE["days"] = days
        state = dict(AUTO_RETRAIN_STATE)
    return jsonify(state)


@app.get("/api/drift")
def api_drift():
    """Отчёт о концептуальном дрейфе (F-THR-03/04)."""
    df = _state_df()
    if df is None:
        return jsonify({"error": "Данные не загружены"}), 400
    service = _request_service()
    df = _filter_service(df, service)
    if df.empty:
        return jsonify({"error": f"Нет данных для сервиса «{service}»"}), 400
    with STATE_LOCK:
        # F-MSV-04: для фильтра по сервису считаем дрейф по его точкам,
        # не используя глобальный отчёт и не запуская автопереобучение.
        stored = None if service else (STATE.get("summary") or {}).get("drift")
    if stored:
        report = dict(stored)
    else:
        report = detect_dataframe_drift(
            df,
            FEATURES,
            reference_tail=CONFIG.drift_reference_tail,
            current_tail=CONFIG.drift_current_tail,
            min_points=CONFIG.drift_min_points,
            psi_threshold=CONFIG.drift_psi_threshold,
            ks_alpha=CONFIG.drift_ks_alpha,
        )
    task = None if service else _maybe_auto_retrain(report)
    if task:
        report = {**report, "auto_retrain": task}
    if service is not None:
        report = {**report, "service": service}
    return jsonify(report)


# ---------------------------------------------------------------------------
# Автоматическое переобучение (F-RET-06)
# ---------------------------------------------------------------------------


def _retrain_task_snapshot(task_id: str) -> dict | None:
    """Копия состояния задачи (без передачи изменяемых объектов наружу)."""
    with RETRAIN_TASKS_LOCK:
        task = RETRAIN_TASKS.get(task_id)
        if task is None:
            return None
        return json.loads(json.dumps(task, ensure_ascii=False, default=str))


def _run_retrain_task(
    task_id: str,
    days: int,
    holdout_frac: float,
    min_f1_improvement: float,
) -> None:
    """Фоновый воркер: запускает переобучение и пишет прогресс в задачу."""

    def progress(stage: str, fraction: float, message: str, extra: dict | None = None) -> None:
        with RETRAIN_TASKS_LOCK:
            task = RETRAIN_TASKS.get(task_id)
            if task is None:
                return
            task["status"] = "running"
            task["stage"] = stage
            task["progress"] = round(float(fraction), 4)
            task["message"] = message
            task["log"].append(f"[{stage}] {message}")
            task["log"] = task["log"][-300:]
            if extra and "loss_history" in extra:
                task["loss_history"] = list(extra["loss_history"])[-500:]

    try:
        with STATE_LOCK:
            df = STATE.get("df")
        if df is None:
            raise ValueError(
                "Данные не загружены: сначала откройте CSV или загрузите источник"
            )
        settings = RetrainConfig(
            days=days,
            holdout_frac=holdout_frac,
            min_f1_improvement=min_f1_improvement,
        )
        report = run_retrain(CONFIG, df, settings=settings, progress=progress)
        if report.get("replaced"):
            # Fallback-модель models/default/ должна остаться актуальной
            # (F-MSV-02): десктоп-приложение загружает ONNX именно оттуда.
            ensure_default_model(MODELS_DIR, refresh=True)
        with RETRAIN_TASKS_LOCK:
            task = RETRAIN_TASKS.get(task_id)
            if task is not None:
                task.update(
                    status="done",
                    stage="done",
                    progress=1.0,
                    message="Переобучение завершено",
                    result=report,
                    finished_at=datetime.now().isoformat(timespec="seconds"),
                )
                task["log"].append(f"[done] {report.get('message', 'Готово')}")
        # Сбрасываем кэш модели, чтобы /api/detect подхватил новый чекпоинт.
        global _MODEL_BUNDLE
        _MODEL_BUNDLE = None
    except Exception as exc:  # noqa: BLE001 - ошибка уходит в задачу, не в лог сервера
        with RETRAIN_TASKS_LOCK:
            task = RETRAIN_TASKS.get(task_id)
            if task is not None:
                task.update(
                    status="error",
                    stage="error",
                    message=f"Ошибка: {exc}",
                    error=str(exc),
                    finished_at=datetime.now().isoformat(timespec="seconds"),
                )


def _create_retrain_task(
    days: int,
    holdout_frac: float,
    min_f1_improvement: float,
    trigger: str = "manual",
) -> dict:
    """Создаёт задачу переобучения и запускает фоновый поток."""
    task_id = uuid.uuid4().hex[:12]
    task = {
        "task_id": task_id,
        "status": "queued",
        "stage": "queued",
        "progress": 0.0,
        "message": "Задача поставлена в очередь",
        "trigger": trigger,
        "days": days,
        "log": [],
        "loss_history": [],
        "result": None,
        "error": None,
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    with RETRAIN_TASKS_LOCK:
        RETRAIN_TASKS[task_id] = task
    thread = threading.Thread(
        target=_run_retrain_task,
        args=(task_id, days, holdout_frac, min_f1_improvement),
        daemon=True,
        name=f"retrain-{task_id}",
    )
    thread.start()
    return task


@app.post("/api/retrain")
def api_retrain():
    """Запускает асинхронное переобучение (F-RET-06).

    Тело: ``{"days": 7, "holdout_frac": 0.2, "min_f1_improvement": 0.01}``.
    Возвращает 202 и ``task_id``; статус — GET /api/retrain/<task_id>.
    """
    payload = request.get_json(silent=True) or {}
    try:
        days = int(payload.get("days", 7))
        holdout_frac = float(payload.get("holdout_frac", 0.2))
        min_f1_improvement = float(payload.get("min_f1_improvement", 0.01))
    except (TypeError, ValueError):
        return jsonify({"error": "Некорректные параметры переобучения"}), 400
    if not 1 <= days <= 365:
        return jsonify({"error": "days должен быть в диапазоне 1..365"}), 400
    if not 0.05 <= holdout_frac <= 0.5:
        return jsonify({"error": "holdout_frac должен быть в диапазоне 0.05..0.5"}), 400
    if min_f1_improvement < 0:
        return jsonify({"error": "min_f1_improvement не может быть отрицательным"}), 400
    with STATE_LOCK:
        if STATE.get("df") is None:
            return jsonify({"error": "Данные не загружены"}), 400

    task = _create_retrain_task(days, holdout_frac, min_f1_improvement)
    return jsonify({"task_id": task["task_id"], "status": "queued"}), 202


@app.get("/api/retrain/<task_id>")
def api_retrain_status(task_id: str):
    """Статус задачи переобучения: прогресс, лог, loss-кривая, результат."""
    task = _retrain_task_snapshot(task_id)
    if task is None:
        return jsonify({"error": "Задача не найдена"}), 404
    return jsonify(task)


@app.get("/api/retrain/<task_id>/stream")
def api_retrain_stream(task_id: str):
    """SSE-поток прогресса переобучения (F-RET-07).

    Отдаёт ``text/event-stream``: каждое изменение снимка задачи приходит
    отдельным событием ``data``, поэтому loss-кривая и лог обновляются в
    реальном времени без polling. Поток закрывается событиями ``done``
    или ``error`` и дублирующим ``end``.
    """
    if _retrain_task_snapshot(task_id) is None:
        return jsonify({"error": "Задача не найдена"}), 404

    def generate():
        last_payload: str | None = None
        deadline = time.monotonic() + 1800  # страховка от «вечного» клиента
        while time.monotonic() < deadline:
            snapshot = _retrain_task_snapshot(task_id)
            if snapshot is None:
                break
            payload = json.dumps(snapshot, ensure_ascii=False, default=str)
            if payload != last_payload:
                yield f"data: {payload}\n\n"
                last_payload = payload
            if snapshot.get("status") in ("done", "error"):
                yield "event: end\ndata: {}\n\n"
                break
            time.sleep(0.4)

    return Response(
        generate(),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@app.get("/api/retrain/history")
def api_retrain_history():
    """История версий моделей models/history/ с метаданными (F-RET-05/07)."""
    versions = load_history(MODEL_PATH.parent / "history")
    versions.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    current_meta = MODEL_PATH.with_name("model_meta.json")
    current: dict = {}
    if current_meta.exists():
        try:
            current = json.loads(current_meta.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            current = {}
    return jsonify(
        {
            "current": current,
            "history": versions[:50],
            "total": len(versions),
        }
    )


@app.get("/reports/<path:filename>")
def report_file(filename: str):
    """Отдаёт графики и файлы отчёта из каталога reports."""
    allowed = {".png", ".jpg", ".jpeg", ".svg", ".md", ".json", ".csv"}
    if Path(filename).suffix.lower() not in allowed:
        abort(404)
    target = (REPORTS_DIR / filename).resolve()
    if REPORTS_DIR.resolve() not in target.parents and target.parent != REPORTS_DIR.resolve():
        abort(404)
    return send_from_directory(REPORTS_DIR, filename)


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Файл слишком большой (максимум 64 МБ)"}), 413


def _default_data_path() -> Path | None:
    for candidate in (BASE_DIR / "reports" / "detections.csv", BASE_DIR / "data" / "telemetry.csv"):
        if candidate.exists():
            return candidate
    return None


def _free_port(preferred: int) -> int:
    """Возвращает preferred, если он свободен, иначе свободный порт ОС."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", preferred))
            return preferred
        except OSError:
            s.bind(("127.0.0.1", 0))
            return int(s.getsockname()[1])


def main() -> None:
    global MODEL_PATH
    parser = argparse.ArgumentParser(description="Веб-дашборд аномалий")
    parser.add_argument("--data", default=None, help="CSV с телеметрией или результатами")
    parser.add_argument("--model", default=str(BASE_DIR / "models" / "model.pt"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--open", action="store_true", help="открыть браузер")
    args = parser.parse_args()

    MODEL_PATH = Path(args.model)
    data_path = Path(args.data) if args.data else _default_data_path()
    if data_path and data_path.exists():
        try:
            load_data(data_path)
            print(f"Данные: {data_path} ({len(STATE['df'])} точек)")
        except (ValueError, FileNotFoundError) as exc:
            print(f"Данные не загружены: {exc}")
    else:
        print("Данные не загружены: загрузите CSV в дашборде.")

    port = _free_port(args.port)
    if port != args.port:
        print(f"Порт {args.port} занят, использую свободный порт {port}")
    url = f"http://localhost:{port}"
    print(f"Дашборд: {url}")
    if args.open:
        webbrowser.open(url)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(
            "ВНИМАНИЕ: дашборд слушает", args.host,
            "— доступен из сети, аутентификации нет. Только для доверенной сети.",
        )
    app.run(host=args.host, port=port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
