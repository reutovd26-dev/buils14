"""Интерпретируемость автоэнкодера (F-INT-01, F-INT-02).

Модуль отвечает на вопрос «почему точка признана аномальной» двумя
способами:

* **Матрица вклада признаков во времени** — поэлементная ошибка
  реконструкции окна ``contribution[i, j] = |x[i, j] - decoder(encoder(x))[i, j]|``
  в стандартизованных единицах. По строкам — минуты окна, по столбцам —
  признаки телеметрии.
* **Counterfactual-анализ** — какие признаки достаточно заменить их
  типичными (медианными) значениями, чтобы ошибка реконструкции упала.
  Считается жадный отбор топ-K признаков и вклад каждого по отдельности.

Модуль не зависит от PyTorch: работа идёт через функцию-предиктор
``predict(raw_windows) -> recon_windows``, поэтому одинаково применим к
PyTorch-чекпоинту (веб-дашборд) и к ONNX Runtime (десктоп).
"""
from __future__ import annotations

from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from .data import ALL_FEATURES, FEATURES

Predictor = Callable[[np.ndarray], np.ndarray]


def torch_predictor(bundle: dict) -> Predictor:
    """Предиктор поверх PyTorch-чекпоинта: raw → reconstruction (raw)."""
    import torch

    model = bundle["model"]
    scaler = bundle["scaler"]
    window = int(bundle["window"])
    arch = str(bundle["arch"])
    mean = np.asarray(scaler.mean_, dtype=np.float64)
    scale = np.asarray(scaler.scale_, dtype=np.float64)
    model.eval()

    def predict(raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=np.float64)
        if raw.ndim == 2:
            raw = raw[None, ...]
        scaled = np.clip((raw - mean) / scale, -8.0, 8.0).astype(np.float32)
        batch = scaled.reshape(len(scaled), -1) if arch == "mlp" else scaled
        with torch.no_grad():
            recon = model(torch.from_numpy(np.ascontiguousarray(batch))).numpy()
        if arch == "mlp":
            recon = recon.reshape(len(raw), window, -1)
        return recon.astype(np.float64) * scale + mean

    return predict


def onnx_predictor(model: dict) -> Predictor:
    """Предиктор поверх ONNX-модели ``desktop_app.load_onnx_model``."""
    window = int(model["window"])
    arch = str(model.get("arch", "mlp"))
    mean = np.asarray(model["mean"], dtype=np.float64)
    scale = np.asarray(model["scale"], dtype=np.float64)
    session = model["session"]
    input_name = model["input_name"]

    def predict(raw: np.ndarray) -> np.ndarray:
        raw = np.asarray(raw, dtype=np.float64)
        if raw.ndim == 2:
            raw = raw[None, ...]
        scaled = np.clip((raw - mean) / scale, -8.0, 8.0).astype(np.float32)
        batch = scaled.reshape(len(scaled), -1) if arch == "mlp" else scaled
        recon = session.run(None, {input_name: np.ascontiguousarray(batch)})[0]
        if arch == "mlp":
            recon = recon.reshape(len(raw), window, -1)
        return recon.astype(np.float64) * scale + mean

    return predict


def _mse(orig: np.ndarray, recon: np.ndarray) -> float:
    return float(np.mean((orig - recon) ** 2))


def _baseline_vector(
    df: pd.DataFrame, columns: Sequence[str], baseline: dict | None = None
) -> np.ndarray:
    """Типичные значения признаков: медиана train (или всего ряда)."""
    if baseline:
        return np.array([float(baseline.get(name, 0.0)) for name in columns])
    part = df
    if "split" in df.columns and (df["split"] == "train").any():
        part = df[df["split"] == "train"]
    if "is_anomaly" in part.columns and (part["is_anomaly"] == 0).any():
        part = part[part["is_anomaly"] == 0]
    return part[list(columns)].median(numeric_only=True).to_numpy(dtype=np.float64)


def contribution_matrix(
    orig: np.ndarray, recon: np.ndarray, mean: np.ndarray, scale: np.ndarray
) -> np.ndarray:
    """``|x - recon|`` в стандартизованных единицах, форма (окно, признаки)."""
    return np.abs((orig - recon) / scale)


def counterfactual_analysis(
    window_values: np.ndarray,
    predict: Predictor,
    baseline: np.ndarray,
    candidate_indices: Iterable[int],
    top_k: int = 3,
    labels: Sequence[str] | None = None,
) -> dict:
    """Жадный counterfactual: какие признаки «объясняют» ошибку окна.

    Для каждого кандидата признак целиком заменяется базовым (медианным)
    значением во всех точках окна, после чего окно заново проходит через
    автоэнкодер. Возвращаются:

    * ``single`` — эффект замены каждого признака по отдельности;
    * ``cumulative`` — жадная последовательность замен (1..K признаков);
    * ``best_features`` — итоговый набор из топ-K признаков.
    """
    labels = list(labels or FEATURES)
    orig = np.asarray(window_values, dtype=np.float64)
    base_error = _mse(orig, predict(orig[None, ...])[0])
    candidates = [int(i) for i in candidate_indices]

    single: list[dict] = []
    for j in candidates:
        variant = orig.copy()
        variant[:, j] = baseline[j]
        error = _mse(variant, predict(variant[None, ...])[0])
        single.append(
            {
                "feature": labels[j],
                "index": j,
                "error_after": error,
                "error_before": base_error,
                "reduction": base_error - error,
                "reduction_pct": (
                    100.0 * (base_error - error) / base_error if base_error else 0.0
                ),
            }
        )
    single.sort(key=lambda row: row["reduction"], reverse=True)

    cumulative: list[dict] = []
    selected: list[int] = []
    remaining = [row["index"] for row in single]
    current_error = base_error
    for step in range(1, min(top_k, len(remaining)) + 1):
        best: tuple[int, float] | None = None
        for j in remaining:
            variant = orig.copy()
            for chosen in selected + [j]:
                variant[:, chosen] = baseline[chosen]
            error = _mse(variant, predict(variant[None, ...])[0])
            if best is None or error < best[1]:
                best = (j, error)
        if best is None:
            break
        chosen_index, error = best
        selected.append(chosen_index)
        remaining.remove(chosen_index)
        cumulative.append(
            {
                "step": step,
                "features": [labels[i] for i in selected],
                "added": labels[chosen_index],
                "error_after": error,
                "error_before": current_error,
                "reduction": current_error - error,
                "reduction_pct": (
                    100.0 * (current_error - error) / base_error if base_error else 0.0
                ),
            }
        )
        current_error = error
        # Ошибка полностью объяснена заменой выбранных признаков —
        # дальнейшее расширение набора не нужно (минимальный достаточный набор).
        if current_error <= 1e-12 * max(base_error, 1.0):
            break

    return {
        "error_before": base_error,
        "error_after": current_error,
        "baseline": {labels[i]: float(baseline[i]) for i in candidates},
        "single": single,
        "cumulative": cumulative,
        "best_features": (
            cumulative[-1]["features"] if cumulative else []
        ),
        "best_reduction_pct": (
            cumulative[-1]["reduction_pct"] if cumulative else 0.0
        ),
    }


def explain_point(
    df: pd.DataFrame,
    predict: Predictor,
    end_index: int,
    window: int,
    mean: np.ndarray,
    scale: np.ndarray,
    top_k: int = 3,
    baseline: dict | None = None,
    feature_names: Sequence[str] = FEATURES,
    all_features: Sequence[str] = ALL_FEATURES,
    timestamps: Sequence | None = None,
) -> dict:
    """Полное объяснение точки: heatmap вкладов + counterfactual + recon.

    ``end_index`` — позиция точки в ``df`` (окно заканчивается в ней).
    Возвращает структуру, готовую к сериализации в JSON для дашборда.
    """
    if window < 2:
        raise ValueError("window должен быть >= 2")
    if end_index < window - 1 or end_index >= len(df):
        raise ValueError(
            f"index должен быть в диапазоне {window - 1}..{len(df) - 1}"
        )

    start = end_index - window + 1
    frame = df.iloc[start : end_index + 1]
    orig = frame[list(all_features)].to_numpy(dtype=np.float64)
    recon = predict(orig[None, ...])[0]
    contribution = contribution_matrix(orig, recon, mean, scale)

    metric_indices = [list(all_features).index(name) for name in feature_names]
    metric_contribution = contribution[:, metric_indices]
    means = metric_contribution.mean(axis=0)
    order = np.argsort(means)[::-1]
    top_features = [feature_names[i] for i in order[:top_k]]

    baseline_vector = _baseline_vector(df, all_features, baseline)
    counterfactual = counterfactual_analysis(
        orig,
        predict,
        baseline_vector,
        metric_indices,
        top_k=top_k,
        labels=list(all_features),
    )
    # Оставляем в отчёте только признаки телеметрии, без календарных.
    counterfactual["single"] = [
        row for row in counterfactual["single"] if row["feature"] in feature_names
    ]
    counterfactual["cumulative"] = [
        {
            **row,
            "features": [name for name in row["features"] if name in feature_names],
        }
        for row in counterfactual["cumulative"]
    ]

    stamps = timestamps if timestamps is not None else frame["timestamp"].tolist()
    return {
        "index": int(end_index),
        "window": int(window),
        "start": str(stamps[0]),
        "end": str(stamps[-1]),
        "timestamps": [str(value) for value in stamps],
        "features": list(feature_names),
        "contribution": metric_contribution.round(6).tolist(),
        "contribution_mean": {
            name: float(means[i]) for i, name in enumerate(feature_names)
        },
        "error_before": _mse(orig, recon),
        "score": _mse(orig, recon),
        "top_features": top_features,
        "original": {
            name: orig[:, i].round(6).tolist()
            for i, name in enumerate(all_features)
        },
        "reconstruction": {
            name: recon[:, i].round(6).tolist()
            for i, name in enumerate(all_features)
        },
        "counterfactual": counterfactual,
    }


def explain_dataframe_point(
    df: pd.DataFrame,
    bundle: dict,
    end_index: int,
    top_k: int = 3,
    baseline: dict | None = None,
) -> dict:
    """Удобная обёртка для PyTorch-чекпоинта."""
    predict = torch_predictor(bundle)
    scaler = bundle["scaler"]
    return explain_point(
        df,
        predict,
        end_index=end_index,
        window=int(bundle["window"]),
        mean=np.asarray(scaler.mean_, dtype=np.float64),
        scale=np.asarray(scaler.scale_, dtype=np.float64),
        top_k=top_k,
        baseline=baseline,
    )
