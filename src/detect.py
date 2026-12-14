"""Обнаружение аномалий: загрузка модели, расчёт ошибок реконструкции, порог."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from numpy.lib.stride_tricks import sliding_window_view

from config import Config
from .data import (
    ALL_FEATURES,
    FEATURES,
    TIME_FEATURES,
    WindowScaler,
    add_time_features,
    split_time,
)
from .drift import detect_dataframe_drift
from .model import build_model
from .threshold import (
    ThresholdSettings,
    apply_thresholds,
    compute_thresholds,
    threshold_summary,
)


def load_model_bundle(path: str | Path) -> dict:
    """Загружает чекпоинт и восстанавливает модель и скейлер."""
    from .checkpoint import load_checkpoint

    bundle = load_checkpoint(path)
    model = build_model(
        arch=bundle["arch"],
        n_features=len(bundle["features"]),
        window=int(bundle["window"]),
        latent_dim=int(bundle["latent_dim"]),
        hidden_dims=tuple(bundle["hidden_dims"]),
        dropout=float(bundle["dropout"]),
    )
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    bundle["model"] = model
    bundle["scaler"] = WindowScaler.from_dict(bundle["scaler"])
    return bundle


def compute_scores_with_features(
    df: pd.DataFrame,
    bundle: dict,
    batch_size: int = 512,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Ошибка реконструкции и вклад каждого признака в ошибку.

    Возвращает кортеж ``(scores, feature_errors)``:

    * ``scores`` — форма ``(N,)``: MSE реконструкции окна, которое
      заканчивается в данной точке ряда (у первых ``window - 1`` точек — NaN);
    * ``feature_errors`` — форма ``(N, n_features)``: средний квадрат ошибки
      реконструкции по окну отдельно для каждого признака. По этому массиву
      определяется, какие метрики внесли наибольший вклад в аномальность.
    """
    model = bundle["model"]
    window = int(bundle["window"])
    scaler = bundle["scaler"]
    flatten = bundle["arch"] == "mlp"
    n_features = len(ALL_FEATURES)

    values = df[ALL_FEATURES].to_numpy(dtype=np.float64)
    scores = np.full(len(df), np.nan)
    feature_errors = np.full((len(df), n_features), np.nan)

    n_windows = len(values) - window + 1
    if n_windows <= 0:
        return scores, feature_errors

    model = model.to(device)
    errors: list[np.ndarray] = []
    feature_chunks: list[np.ndarray] = []
    with torch.no_grad():
        # Окна обрабатываются пакетами, чтобы не держать в памяти весь
        # трёхмерный массив (для длинных рядов он занимает сотни мегабайт).
        for start in range(0, n_windows, batch_size):
            end = min(start + batch_size, n_windows)
            block = values[start : end + window - 1]
            batch_np = sliding_window_view(block, (window, n_features))[:, 0]
            Xb = scaler.transform(batch_np).astype(np.float32)
            if flatten:
                Xb = Xb.reshape(len(Xb), -1)
            batch = torch.from_numpy(np.ascontiguousarray(Xb)).to(device)
            recon = model(batch)
            if flatten:
                recon = recon.view(len(batch), window, n_features)
                batch = batch.view(len(batch), window, n_features)
            squared = (recon - batch) ** 2
            errors.append(squared.mean(dim=(1, 2)).cpu().numpy())
            feature_chunks.append(squared.mean(dim=1).cpu().numpy())

    scores[window - 1 :] = np.concatenate(errors)
    feature_errors[window - 1 :] = np.concatenate(feature_chunks)
    return scores, feature_errors


def compute_scores(
    df: pd.DataFrame,
    bundle: dict,
    batch_size: int = 512,
    device: str = "cpu",
) -> np.ndarray:
    """Ошибка реконструкции для каждой точки ряда (окно заканчивается в точке)."""
    return compute_scores_with_features(df, bundle, batch_size, device)[0]


def top_features_labels(
    feature_errors: np.ndarray,
    names: list[str],
    top_k: int = 3,
) -> list[str]:
    """Возвращает строку с ``top_k`` признаками, сильнее всего искажающими окно."""
    result: list[str] = []
    for row in feature_errors:
        finite = np.isfinite(row)
        if not finite.any():
            result.append("")
            continue
        values = np.where(finite, row, -np.inf)
        order = np.argsort(values)[::-1][:top_k]
        result.append(";".join(names[i] for i in order))
    return result


def select_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    mode: str = "auto",
    quantile: float = 0.995,
) -> tuple[float, str]:
    """Подбирает порог: по F1 на валидации (auto) или по квантилю."""
    mask = np.isfinite(scores)
    s = scores[mask]
    y = labels[mask]

    if len(s) == 0:
        return 0.0, "empty"

    if mode == "quantile" or y.sum() == 0:
        return float(np.quantile(s, quantile)), "quantile"

    candidates = np.unique(np.quantile(s, np.linspace(0.50, 0.9999, 600)))
    best_f1, best_t = -1.0, float(candidates[-1])
    for threshold in candidates:
        pred = s >= threshold
        tp = int(((pred) & (y == 1)).sum())
        fp = int(((pred) & (y == 0)).sum())
        fn = int(((~pred) & (y == 1)).sum())
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom > 0 else 0.0
        if f1 > best_f1 + 1e-12:
            best_f1, best_t = f1, float(threshold)
    return best_t, "auto"


def run_detection(
    cfg: Config,
    df: pd.DataFrame,
    bundle: dict,
    threshold_mode: str | None = None,
    threshold_value: float | None = None,
    threshold_settings: ThresholdSettings | None = None,
    detect_drift: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Считает оценки и применяет статический или динамический порог.

    Динамический порог (``rolling_stats`` / ``ewma`` / ``rolling_quantile``)
    считается причинно для каждой точки ряда; статический — подбирается
    на валидации как раньше. При ``detect_drift=True`` в сводку добавляется
    структурированный отчёт о дрейфе.
    """
    cfg.ensure_dirs()
    missing = [column for column in ALL_FEATURES if column not in df.columns]
    if missing:
        df = add_time_features(df)
    df = split_time(df, cfg.train_frac, cfg.val_frac).copy()
    df["score"], feature_errors = compute_scores_with_features(df, bundle)
    df["top_features"] = top_features_labels(
        feature_errors[:, : len(FEATURES)], FEATURES, top_k=3
    )

    mode = threshold_mode or cfg.threshold_mode
    val = df[df["split"] == "val"]
    settings = threshold_settings or ThresholdSettings.from_config(cfg)

    if threshold_value is not None:
        threshold, method = float(threshold_value), "manual"
        thresholds = np.full(len(df), threshold, dtype=np.float64)
        df["is_anomaly_pred"] = apply_thresholds(df["score"].to_numpy(), thresholds)
    else:
        base_threshold, base_method = select_threshold(
            val["score"].to_numpy(dtype=np.float64),
            val["is_anomaly"].to_numpy(dtype=np.int64),
            mode=mode,
            quantile=cfg.threshold_quantile,
        )
        if settings.method == "static":
            threshold, method = base_threshold, base_method
            thresholds = np.full(len(df), threshold, dtype=np.float64)
            df["is_anomaly_pred"] = apply_thresholds(df["score"].to_numpy(), thresholds)
        else:
            thresholds = compute_thresholds(
                df["score"].to_numpy(dtype=np.float64),
                settings,
                fallback=base_threshold,
            )
            method = settings.method
            threshold = float(np.nanmedian(thresholds))
            df["is_anomaly_pred"] = apply_thresholds(
                df["score"].to_numpy(), thresholds
            )

    df["threshold"] = thresholds

    test = df[df["split"] == "test"]
    summary = {
        "threshold": float(threshold),
        "threshold_method": method,
        "threshold_mode": (
            "manual"
            if threshold_value is not None
            else ("static" if method != settings.method else settings.method)
        ),
        "threshold_settings": settings.to_dict(),
        "threshold_summary": threshold_summary(df["score"].to_numpy(), thresholds),
        "model_arch": bundle["arch"],
        "window": int(bundle["window"]),
        "latent_dim": int(bundle["latent_dim"]),
        "total_points": int(len(df)),
        "anomalies_true": int(df["is_anomaly"].sum()),
        "anomalies_predicted": int(df["is_anomaly_pred"].sum()),
        "test_points": int(len(test)),
        "test_true": int(test["is_anomaly"].sum()),
        "test_predicted": int(test["is_anomaly_pred"].sum()),
        "splits": {
            "train": [df["timestamp"].min().isoformat(), None],
            "val": [None, None],
            "test": [None, df["timestamp"].max().isoformat()],
        },
    }
    for name in ("train", "val", "test"):
        part = df[df["split"] == name]
        if len(part):
            summary["splits"][name] = [
                part["timestamp"].min().isoformat(),
                part["timestamp"].max().isoformat(),
            ]

    if detect_drift:
        summary["drift"] = detect_dataframe_drift(
            df,
            FEATURES,
            reference_tail=cfg.drift_reference_tail,
            current_tail=cfg.drift_current_tail,
            min_points=cfg.drift_min_points,
            psi_threshold=cfg.drift_psi_threshold,
            ks_alpha=cfg.drift_ks_alpha,
        )
    return df, summary


def save_results(df: pd.DataFrame, summary: dict, out_csv: Path, out_json: Path) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    columns = [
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
    ]
    for column in ("anomaly_id", "top_features"):
        if column not in df.columns:
            df[column] = -1 if column == "anomaly_id" else ""
    df[columns].to_csv(out_csv, index=False)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
