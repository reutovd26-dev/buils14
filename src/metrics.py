"""Метрики качества обнаружения аномалий.

Точечные метрики считаются двумя способами:
* строгие (strict) — по каждой точке ряда;
* с допуском (adjusted) — точки в «хвосте» после события (окно, в котором
  аномальная история ещё влияет на оценку) исключаются из расчёта, так как
  их метка неоднозначна.

Дополнительно считаются событийные метрики: доля обнаруженных инцидентов,
задержка обнаружения и число ложных тревог.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def classification_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray
) -> dict:
    """Точечные метрики: precision, recall, F1, ROC-AUC, PR-AUC."""
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    precision = _safe_div(tp, tp + fp)
    recall = _safe_div(tp, tp + fn)
    f1 = _safe_div(2 * precision * recall, precision + recall)
    accuracy = _safe_div(tp + tn, tp + fp + fn + tn)

    metrics = {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
    }
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, scores))
        metrics["pr_auc"] = float(average_precision_score(y_true, scores))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
    return metrics


def event_spans(df: pd.DataFrame) -> list[dict]:
    """Истинные события аномалий: по anomaly_id или по подряд идущим точкам."""
    events: list[dict] = []
    mask = df["is_anomaly"].to_numpy() == 1
    if not mask.any():
        return events

    if "anomaly_id" in df.columns and (df["anomaly_id"] > 0).any():
        for anomaly_id in pd.unique(df.loc[mask, "anomaly_id"]):
            part = df[(df["anomaly_id"] == anomaly_id) & mask]
            events.append(
                {
                    "start": part["timestamp"].min(),
                    "end": part["timestamp"].max(),
                    "type": str(part["anomaly_type"].iloc[0]),
                }
            )
        return events

    starts = np.flatnonzero(mask & ~np.concatenate(([False], mask[:-1])))
    ends = np.flatnonzero(mask & ~np.concatenate((mask[1:], [False])))
    for s, e in zip(starts, ends):
        events.append(
            {
                "start": df["timestamp"].iloc[s],
                "end": df["timestamp"].iloc[e],
                "type": str(df["anomaly_type"].iloc[s]) if "anomaly_type" in df else "",
            }
        )
    return events


def tolerance_mask(df: pd.DataFrame, window: int) -> np.ndarray:
    """Маска точек, пригодных для честного точечного расчёта.

    Исключаются точки в интервале (конец события, конец события + window]:
    их оценка ещё повышена из-за аномальной истории в окне, хотя метка 0.
    """
    keep = np.ones(len(df), dtype=bool)
    for event in event_spans(df):
        tail = (df["timestamp"] > event["end"]) & (
            df["timestamp"] <= event["end"] + pd.Timedelta(minutes=window)
        )
        keep &= ~tail.to_numpy()
    return keep


def adjusted_point_metrics(df: pd.DataFrame, window: int) -> dict:
    """Точечные метрики без «хвостов» после событий."""
    part = df.dropna(subset=["score"]).copy()
    if part.empty:
        return {}
    keep = tolerance_mask(part, window)
    y = part["is_anomaly"].to_numpy(dtype=np.int64)[keep]
    p = part["is_anomaly_pred"].to_numpy(dtype=np.int64)[keep]
    s = part["score"].to_numpy(dtype=np.float64)[keep]
    metrics = classification_metrics(y, p, s)
    metrics["points_evaluated"] = int(keep.sum())
    metrics["points_excluded"] = int((~keep).sum())
    return metrics


def predicted_episodes(
    df: pd.DataFrame, gap_minutes: int = 5, min_points: int = 3
) -> list[dict]:
    """Объединяет предсказанные точки в эпизоды (с допуском на разрывы).

    Эпизоды короче ``min_points`` точек считаются шумом и отбрасываются —
    так же поступает реальная система алертинга.
    """
    part = df.dropna(subset=["score"])
    pred = part["is_anomaly_pred"].to_numpy() == 1
    if not pred.any():
        return []
    timestamps = part["timestamp"].to_numpy()
    change = np.flatnonzero(pred[1:] != pred[:-1]) + 1
    bounds = [0, *change.tolist(), len(pred)]
    episodes: list[dict] = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        if not pred[s]:
            continue
        start = pd.Timestamp(timestamps[s])
        end = pd.Timestamp(timestamps[e - 1])
        if episodes and (start - episodes[-1]["end"]) <= pd.Timedelta(minutes=gap_minutes):
            episodes[-1]["end"] = end
            episodes[-1]["points"] += int(e - s)
            episodes[-1]["max_score"] = max(
                episodes[-1]["max_score"], float(part["score"].iloc[s:e].max())
            )
        else:
            episodes.append(
                {
                    "start": start,
                    "end": end,
                    "points": int(e - s),
                    "max_score": float(part["score"].iloc[s:e].max()),
                }
            )
    return [episode for episode in episodes if episode["points"] >= min_points]


def event_metrics(df: pd.DataFrame, window: int) -> dict:
    """Событийные метрики: обнаружение, задержка, ложные тревоги."""
    events = event_spans(df)
    part = df.dropna(subset=["score"])
    detected = 0
    delays: list[float] = []
    for event in events:
        end_limit = event["end"] + pd.Timedelta(minutes=window)
        segment = part[
            (part["timestamp"] >= event["start"]) & (part["timestamp"] <= end_limit)
        ]
        hits = segment.index[segment["is_anomaly_pred"] == 1]
        if len(hits):
            detected += 1
            delays.append(
                (part.loc[hits[0], "timestamp"] - event["start"]).total_seconds() / 60.0
            )

    false_alarms = 0
    for episode in predicted_episodes(df):
        overlap = any(
            episode["start"] <= event["end"] + pd.Timedelta(minutes=window)
            and episode["end"] >= event["start"]
            for event in events
        )
        if not overlap:
            false_alarms += 1

    return {
        "total_events": len(events),
        "detected_events": detected,
        "detection_rate": _safe_div(detected, len(events)),
        "mean_delay_min": float(np.mean(delays)) if delays else None,
        "max_delay_min": float(np.max(delays)) if delays else None,
        "false_alarm_episodes": false_alarms,
    }
