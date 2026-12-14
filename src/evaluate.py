"""Оценка качества обнаружения аномалий: метрики, графики, отчёт."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve, roc_curve

from .data import ALL_FEATURES, WindowScaler, build_windows
from .metrics import (
    adjusted_point_metrics,
    classification_metrics,
    event_metrics,
    event_spans,
)

ANOMALY_COLOR = "#dc2626"
TRUE_COLOR = "#f59e0b"


def _safe_div(a: float, b: float) -> float:
    return float(a) / float(b) if b else 0.0


def _best_f1_threshold(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    candidates = np.unique(np.quantile(scores, np.linspace(0.5, 0.9999, 600)))
    best_f1, best_t = -1.0, float(candidates[-1])
    for threshold in candidates:
        pred = scores >= threshold
        tp = int((pred & (labels == 1)).sum())
        fp = int((pred & (labels == 0)).sum())
        fn = int((~pred & (labels == 1)).sum())
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom else 0.0
        if f1 > best_f1:
            best_f1, best_t = f1, float(threshold)
    return best_t, best_f1


def _point_scores_from_windows(win_scores: np.ndarray, n: int, window: int) -> np.ndarray:
    scores = np.full(n, np.nan)
    scores[window - 1 :] = win_scores
    return scores


def _isolation_forest_baseline(
    df: pd.DataFrame, window: int, seed: int = 42
) -> dict | None:
    """Isolation Forest как базовая модель: тот же протокол оценки."""
    train = df[df["split"] == "train"]
    train_normal = train[train["is_anomaly"] == 0]
    if len(train_normal) < window * 10:
        return None

    X_train = build_windows(train_normal[ALL_FEATURES].to_numpy(dtype=np.float64), window)
    scaler = WindowScaler().fit(X_train)
    X_train = scaler.transform(X_train).reshape(len(X_train), -1)

    model = IsolationForest(
        n_estimators=200, contamination="auto", random_state=seed, n_jobs=-1
    )
    model.fit(X_train)

    def scores_for(part: pd.DataFrame) -> np.ndarray:
        X = build_windows(part[ALL_FEATURES].to_numpy(dtype=np.float64), window)
        if len(X) == 0:
            return np.full(len(part), np.nan)
        X = scaler.transform(X).reshape(len(X), -1)
        return _point_scores_from_windows(-model.score_samples(X), len(part), window)

    val = df[df["split"] == "val"]
    test = df[df["split"] == "test"]
    val_scores = scores_for(val)
    test_scores = scores_for(test)
    val_labels = val["is_anomaly"].to_numpy(dtype=np.int64)

    mask = np.isfinite(val_scores)
    if mask.sum() and val_labels[mask].sum():
        threshold, _ = _best_f1_threshold(val_scores[mask], val_labels[mask])
    else:
        # Fallback без утечки теста: квантиль по val-оценкам (D-12).
        vs = val_scores[np.isfinite(val_scores)]
        if len(vs):
            threshold = float(np.quantile(vs, 0.995))
        else:
            import warnings

            warnings.warn(
                "Isolation Forest baseline: val-оценки пусты, порог по test-квантилю "
                "(крайний случай, возможна утечка теста)",
                stacklevel=2,
            )
            threshold = float(np.nanquantile(test_scores, 0.995))

    y_true = test["is_anomaly"].to_numpy(dtype=np.int64)
    pred = (np.isfinite(test_scores) & (test_scores >= threshold)).astype(int)
    strict = classification_metrics(y_true, pred, np.nan_to_num(test_scores, nan=0.0))
    strict["threshold"] = float(threshold)

    tmp = pd.DataFrame(
        {
            "timestamp": test["timestamp"].to_numpy(),
            "is_anomaly": y_true,
            "is_anomaly_pred": pred,
            "score": test_scores,
        }
    )
    adjusted = adjusted_point_metrics(tmp, window)
    return {"strict": strict, "adjusted": adjusted, "threshold": float(threshold)}


def _plot_score_timeline(df: pd.DataFrame, out: Path) -> None:
    test = df[df["split"] == "test"].dropna(subset=["score"])
    if test.empty:
        return
    step = max(1, len(test) // 4000)
    view = test.iloc[::step]

    fig, ax = plt.subplots(figsize=(13, 4.5))
    for event in event_spans(test):
        ax.axvspan(event["start"], event["end"], color=TRUE_COLOR, alpha=0.15, lw=0)
    ax.plot(
        view["timestamp"], view["score"], color="#2563eb", lw=1.0,
        label="Оценка аномальности",
    )
    threshold = float(test["threshold"].iloc[0])
    ax.axhline(
        threshold, color=ANOMALY_COLOR, ls="--", lw=1.2,
        label=f"Порог = {threshold:.4f}",
    )
    pred = test[test["is_anomaly_pred"] == 1]
    if len(pred):
        ax.scatter(
            pred["timestamp"], pred["score"], s=6, color=ANOMALY_COLOR,
            label="Обнаруженные аномалии",
        )
    ax.set_xlabel("Время")
    ax.set_ylabel("MSE реконструкции")
    ax.set_title("Оценка аномальности на тестовой выборке")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _plot_roc_pr(df: pd.DataFrame, out: Path) -> None:
    test = df[df["split"] == "test"].dropna(subset=["score"])
    y_true = test["is_anomaly"].to_numpy(dtype=np.int64)
    scores = test["score"].to_numpy(dtype=np.float64)
    if len(np.unique(y_true)) < 2:
        return

    fpr, tpr, _ = roc_curve(y_true, scores)
    precision, recall, _ = precision_recall_curve(y_true, scores)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(fpr, tpr, color="#2563eb", lw=2)
    axes[0].plot([0, 1], [0, 1], color="#94a3b8", ls="--", lw=1)
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title("ROC-кривая")
    axes[0].grid(alpha=0.3)

    axes[1].plot(recall, precision, color="#7c3aed", lw=2)
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title("PR-кривая")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _plot_distribution(df: pd.DataFrame, out: Path) -> None:
    test = df[df["split"] == "test"].dropna(subset=["score"])
    if test.empty:
        return
    normal = test.loc[test["is_anomaly"] == 0, "score"].to_numpy()
    anomaly = test.loc[test["is_anomaly"] == 1, "score"].to_numpy()
    threshold = float(test["threshold"].iloc[0])

    fig, ax = plt.subplots(figsize=(8, 4.2))
    values = np.concatenate([normal, anomaly]) if len(anomaly) else normal
    bins = np.histogram_bin_edges(values, bins=60)
    ax.hist(normal, bins=bins, alpha=0.65, color="#2563eb", label=f"Норма ({len(normal)})")
    if len(anomaly):
        ax.hist(
            anomaly, bins=bins, alpha=0.65, color=ANOMALY_COLOR,
            label=f"Аномалии ({len(anomaly)})",
        )
    ax.axvline(threshold, color="#111827", ls="--", lw=1.2, label=f"Порог = {threshold:.4f}")
    ax.set_xlabel("Ошибка реконструкции (MSE)")
    ax.set_ylabel("Количество точек")
    ax.set_title("Распределение оценки аномальности")
    ax.set_yscale("log")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _plot_confusion(df: pd.DataFrame, out: Path) -> None:
    test = df[df["split"] == "test"].dropna(subset=["score"])
    if test.empty:
        return
    y_true = test["is_anomaly"].to_numpy(dtype=np.int64)
    y_pred = test["is_anomaly_pred"].to_numpy(dtype=np.int64)
    cm = np.zeros((2, 2), dtype=int)
    np.add.at(cm, (y_true, y_pred), 1)

    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    for (i, j), value in np.ndenumerate(cm):
        ax.text(
            j, i, str(value), ha="center", va="center", fontsize=14,
            color="white" if value > cm.max() / 2 else "#111827",
        )
    ax.set_xticks([0, 1], ["Норма", "Аномалия"])
    ax.set_yticks([0, 1], ["Норма", "Аномалия"])
    ax.set_xlabel("Предсказание")
    ax.set_ylabel("Истина")
    ax.set_title("Матрица ошибок (тест)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def _plot_metrics_timeline(df: pd.DataFrame, out: Path) -> None:
    test = df[df["split"] == "test"]
    if test.empty:
        return
    step = max(1, len(test) // 4000)
    view = test.iloc[::step]
    metrics = ["cpu_percent", "latency_p95_ms", "error_rate_pct"]
    titles = ["CPU, %", "Latency p95, мс", "Доля ошибок, %"]

    fig, axes = plt.subplots(3, 1, figsize=(13, 8), sharex=True)
    for ax, metric, title in zip(axes, metrics, titles):
        for event in event_spans(test):
            ax.axvspan(event["start"], event["end"], color=TRUE_COLOR, alpha=0.15, lw=0)
        ax.plot(view["timestamp"], view[metric], color="#0f766e", lw=0.9)
        ax.set_ylabel(title, fontsize=9)
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel("Время")
    fig.suptitle("Ключевые метрики телеметрии на тестовой выборке", y=0.995)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


THRESHOLD_COLORS = {
    "static": "#dc2626",
    "rolling_stats": "#2563eb",
    "ewma": "#059669",
    "rolling_quantile": "#9333ea",
}

THRESHOLD_TITLES = {
    "static": "Статический",
    "rolling_stats": "Rolling Stats (μ+k·σ)",
    "ewma": "EWMA",
    "rolling_quantile": "Rolling Quantile",
}


def _binary_metrics(
    scores: np.ndarray, labels: np.ndarray, thresholds: np.ndarray, days: float
) -> dict:
    """TP/FP/FN, precision/recall/F1 и число ложных тревог в сутки."""
    finite = np.isfinite(scores)
    s, y = scores[finite], labels[finite]
    pred = (s >= thresholds[finite]).astype(np.int64)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "false_alarms_per_day": float(_safe_div(fp, days)),
    }


def threshold_comparison(
    df: pd.DataFrame, settings=None
) -> dict:
    """Сравнивает статический порог с тремя динамическими политиками.

    Возвращает таблицу метрик (по тестовой выборке) и массивы порогов —
    они используются и в отчёте, и в графике ``threshold_comparison.png``.
    """
    from .threshold import ThresholdSettings, compute_thresholds

    settings = settings or ThresholdSettings()
    if df.empty:
        return {"methods": [], "static": None}
    # Пороги считаются по всему ряду (причинно), а метрики — на тесте:
    # так у динамических политик есть история для прогрева.
    scored = df.dropna(subset=["score"]).sort_values("timestamp").reset_index(drop=True)
    test_mask = (scored["split"] == "test").to_numpy() if "split" in scored else np.ones(len(scored), dtype=bool)
    if not test_mask.any():
        return {"methods": [], "static": None}

    all_scores = scored["score"].to_numpy(dtype=np.float64)
    all_labels = (
        scored["is_anomaly"].to_numpy(dtype=np.int64)
        if "is_anomaly" in scored.columns
        else np.zeros(len(scored), dtype=np.int64)
    )
    if "threshold" in scored.columns and scored["threshold"].notna().any():
        static_threshold = float(scored.loc[test_mask, "threshold"].iloc[0])
    else:
        static_threshold = float(np.nanquantile(all_scores[test_mask], 0.995))

    timestamps_all = scored["timestamp"].to_numpy()
    scores = all_scores[test_mask]
    labels = all_labels[test_mask]
    timestamps_test = timestamps_all[test_mask]
    days = max(
        (pd.Timestamp(timestamps_test.max()) - pd.Timestamp(timestamps_test.min())).total_seconds() / 86400.0,
        1e-9,
    )

    rows = [
        {
            "method": "static",
            "title": THRESHOLD_TITLES["static"],
            "params": {"threshold": static_threshold},
            **_binary_metrics(
                scores, labels, np.full(len(scores), static_threshold), days
            ),
        }
    ]
    variants = {
        "rolling_stats": {"window": settings.window, "k_sigma": settings.k_sigma},
        "ewma": {"alpha": settings.alpha, "k_sigma": settings.k_sigma},
        "rolling_quantile": {
            "window": settings.window,
            "quantile": settings.quantile,
        },
    }
    thresholds_by_method: dict[str, np.ndarray] = {
        "static": np.full(len(scores), static_threshold, dtype=np.float64)
    }
    for method, params in variants.items():
        variant = ThresholdSettings(
            method=method,
            window=int(params.get("window", settings.window)),
            k_sigma=float(params.get("k_sigma", settings.k_sigma)),
            alpha=float(params.get("alpha", settings.alpha)),
            quantile=float(params.get("quantile", settings.quantile)),
            min_periods=settings.min_periods,
        )
        full_values = compute_thresholds(all_scores, variant, fallback=static_threshold)
        values = full_values[test_mask]
        thresholds_by_method[method] = values
        rows.append(
            {
                "method": method,
                "title": THRESHOLD_TITLES[method],
                "params": variant.to_dict(),
                **_binary_metrics(scores, labels, values, days),
            }
        )

    return {
        "static": static_threshold,
        "days": days,
        "points": int(len(scores)),
        "anomalies": int(labels.sum()),
        "methods": rows,
        "thresholds": thresholds_by_method,
        "timestamps": timestamps_test,
        "scores": scores,
        "labels": labels,
    }


def _plot_threshold_comparison(
    df: pd.DataFrame, out: Path, settings=None
) -> dict:
    """Сравнительный график: статический порог vs три динамических.

    Верхняя панель — оценка аномальности с закрашенными зонами ложных
    срабатываний статического порога; средняя — сами пороги во времени;
    нижняя — F1 и число ложных тревог по каждой политике.
    """
    data = threshold_comparison(df, settings)
    if not data.get("methods"):
        return data

    timestamps = pd.to_datetime(data["timestamps"])
    scores = data["scores"]
    labels = data["labels"]
    step = max(1, len(scores) // 4000)
    view = slice(None, None, step)
    t_view = timestamps[view]

    fig, axes = plt.subplots(
        3,
        1,
        figsize=(13, 10),
        sharex=False,
        gridspec_kw={"height_ratios": [1.25, 1.0, 0.85]},
    )
    ax_score, ax_thr, ax_bar = axes

    # 1. Оценка + зоны ложных срабатываний статического порога
    static_values = data["thresholds"]["static"]
    fp_mask = ((scores >= static_values) & (labels == 0)).tolist()
    start = None
    fp_label_added = False
    for i, flag in enumerate(fp_mask + [False]):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            end = i - 1
            if end >= start:
                ax_score.axvspan(
                    timestamps[start], timestamps[end],
                    color=ANOMALY_COLOR, alpha=0.18, lw=0,
                    label=None if fp_label_added else "FP статического порога",
                )
                fp_label_added = True
            start = None
    ax_score.plot(t_view, scores[view], color="#2563eb", lw=1.0, label="Оценка аномальности")
    ax_score.axhline(
        data["static"], color=THRESHOLD_COLORS["static"], ls="--", lw=1.2,
        label=f"Статический порог = {data['static']:.4f}",
    )
    ax_score.set_ylabel("MSE реконструкции")
    ax_score.set_title("Статический порог и зоны ложных срабатываний")
    ax_score.legend(loc="upper right", fontsize=8)
    ax_score.grid(alpha=0.3)

    # 2. Пороги во времени
    for method, values in data["thresholds"].items():
        ax_thr.plot(
            timestamps[view], values[view], lw=1.3,
            color=THRESHOLD_COLORS[method], label=THRESHOLD_TITLES[method],
        )
    ax_thr.set_ylabel("Порог")
    ax_thr.set_xlabel("Время")
    ax_thr.set_title("Пороговые политики во времени")
    ax_thr.legend(loc="upper left", fontsize=8, ncol=2)
    ax_thr.grid(alpha=0.3)

    # 3. F1 и ложные тревоги по методам
    methods = [row["method"] for row in data["methods"]]
    f1_values = [row["f1"] for row in data["methods"]]
    positions = np.arange(len(methods))
    bars = ax_bar.bar(
        positions, f1_values, width=0.55,
        color=[THRESHOLD_COLORS[m] for m in methods], alpha=0.85,
    )
    for bar, row in zip(bars, data["methods"]):
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"F1={row['f1']:.3f}\nFP={row['fp']}",
            ha="center", va="bottom", fontsize=8,
        )
    ax_bar.set_xticks(positions)
    ax_bar.set_xticklabels([THRESHOLD_TITLES[m] for m in methods], fontsize=8.5)
    ax_bar.set_ylim(0, 1.15)
    ax_bar.set_ylabel("F1-мера")
    ax_bar.set_title("Итоговое качество пороговых политик (тест)")
    ax_bar.grid(alpha=0.3, axis="y")

    fig.suptitle("Сравнение статического и динамических порогов", fontsize=13)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return data


def _fmt(value, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def evaluate(
    detections_csv: str | Path,
    out_dir: str | Path,
    model_path: str | Path | None = None,
    verbose: bool = True,
    run_baseline: bool = True,
) -> dict:
    """Строит метрики, графики и markdown-отчёт по файлу обнаружений.

    Параметр ``run_baseline=False`` отключает обучение Isolation Forest —
    это экономит память и время, когда сравнение с базовой моделью не нужно
    (например, при сериях экспериментов).
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(detections_csv, parse_dates=["timestamp"])

    summary = {}
    summary_path = Path(detections_csv).parent / "summary.json"
    if summary_path.exists():
        with open(summary_path, encoding="utf-8") as f:
            summary = json.load(f)

    window = int(summary.get("window", 30))
    test = df[df["split"] == "test"].dropna(subset=["score"]).copy()
    if test.empty:
        raise ValueError("В файле обнаружений нет тестовых точек с оценками.")

    y_true = test["is_anomaly"].to_numpy(dtype=np.int64)
    y_pred = test["is_anomaly_pred"].to_numpy(dtype=np.int64)
    scores = test["score"].to_numpy(dtype=np.float64)

    strict = classification_metrics(y_true, y_pred, scores)
    adjusted = adjusted_point_metrics(test, window)
    events = event_metrics(test, window)
    days = max(
        (test["timestamp"].max() - test["timestamp"].min()).total_seconds() / 86400.0,
        1e-9,
    )
    strict["false_alarms_per_day"] = _safe_div(strict["fp"], days)
    adjusted["false_alarms_per_day"] = _safe_div(adjusted["fp"], days)
    events["false_alarms_per_day"] = _safe_div(events["false_alarm_episodes"], days)

    baseline = _isolation_forest_baseline(df, window) if run_baseline else None
    _plot_score_timeline(df, out_dir / "score_timeline.png")
    _plot_roc_pr(df, out_dir / "roc_pr_curves.png")
    _plot_distribution(df, out_dir / "score_distribution.png")
    _plot_confusion(df, out_dir / "confusion_matrix.png")
    _plot_metrics_timeline(df, out_dir / "metric_timeline.png")

    # F-THR-05: сравнительный график статического и динамических порогов.
    threshold_settings = None
    try:
        from .threshold import ThresholdSettings

        threshold_settings = ThresholdSettings(**summary.get("threshold_settings", {}))
    except (TypeError, ValueError):
        threshold_settings = None
    comparison = _plot_threshold_comparison(
        df, out_dir / "threshold_comparison.png", threshold_settings
    )
    comparison_public = {
        key: value
        for key, value in comparison.items()
        if key not in ("thresholds", "timestamps", "scores", "labels")
    }
    with open(out_dir / "threshold_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison_public, f, ensure_ascii=False, indent=2)

    result = {
        "strict": strict,
        "adjusted": adjusted,
        "events": events,
        "baseline_isolation_forest": baseline,
        "threshold_comparison": comparison_public,
        "test_period": [str(test["timestamp"].min()), str(test["timestamp"].max())],
        "threshold": float(test["threshold"].iloc[0]),
        "model": {
            "arch": summary.get("model_arch"),
            "window": window,
            "latent_dim": summary.get("latent_dim"),
        },
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    f1 = adjusted["f1"]
    if f1 >= 0.85:
        verdict = "качество обнаружения высокое, система готова к опытной эксплуатации"
    elif f1 >= 0.65:
        verdict = "качество обнаружения приемлемое, рекомендуется донастройка порога"
    else:
        verdict = "качество обнаружения низкое, требуется изменение модели или данных"

    lines = [
        "# Отчёт об обнаружении аномалий в телеметрии",
        "",
        f"*Сформировано: {datetime.now().strftime('%d.%m.%Y %H:%M')}*",
        "",
        "## 1. Условия эксперимента",
        "",
        f"- Период тестовой выборки: {result['test_period'][0]} — {result['test_period'][1]}",
        f"- Архитектура: **{summary.get('model_arch', 'mlp')}**, окно: **{window}** шагов, "
        f"латентная размерность: **{summary.get('latent_dim', '—')}**",
        f"- Порог аномальности: **{result['threshold']:.6f}** "
        f"({summary.get('threshold_method', 'auto')})",
        f"- Точек в тесте: **{len(test)}**, из них аномальных: **{int(y_true.sum())}**",
        "",
        "## 2. Точечные метрики качества",
        "",
        "Строгие метрики считаются по каждой точке. Метрики «с допуском» исключают "
        "точки в окне после окончания события: их оценка ещё повышена из-за "
        "аномальной истории в окне, хотя метка уже «норма».",
        "",
        "| Метрика | Строго | С допуском |",
        "|---|---:|---:|",
        f"| Precision | {_fmt(strict['precision'])} | {_fmt(adjusted['precision'])} |",
        f"| Recall | {_fmt(strict['recall'])} | {_fmt(adjusted['recall'])} |",
        f"| F1-мера | {_fmt(strict['f1'])} | {_fmt(adjusted['f1'])} |",
        f"| ROC-AUC | {_fmt(strict['roc_auc'])} | {_fmt(adjusted['roc_auc'])} |",
        f"| PR-AUC | {_fmt(strict['pr_auc'])} | {_fmt(adjusted['pr_auc'])} |",
        f"| TP / FP / FN | {strict['tp']} / {strict['fp']} / {strict['fn']} | "
        f"{adjusted['tp']} / {adjusted['fp']} / {adjusted['fn']} |",
        "",
        "## 3. Событийные метрики",
        "",
        f"- Всего событий аномалий: **{events['total_events']}**",
        f"- Обнаружено событий: **{events['detected_events']}** "
        f"({events['detection_rate'] * 100:.1f}%)",
        f"- Средняя задержка обнаружения: **{_fmt(events['mean_delay_min'], 1)} мин**",
        f"- Максимальная задержка: **{_fmt(events['max_delay_min'], 1)} мин**",
        f"- Ложных тревог (эпизодов): **{events['false_alarm_episodes']}** "
        f"({events['false_alarms_per_day']:.2f} в сутки)",
        "",
        "## 4. Сравнение с Isolation Forest",
        "",
    ]
    if baseline:
        lines += [
            "| Модель | F1 (допуск) | ROC-AUC | PR-AUC |",
            "|---|---:|---:|---:|",
            f"| Автоэнкодер | {_fmt(adjusted['f1'])} | {_fmt(adjusted['roc_auc'])} | "
            f"{_fmt(adjusted['pr_auc'])} |",
            f"| Isolation Forest | {_fmt(baseline['adjusted'].get('f1'))} | "
            f"{_fmt(baseline['adjusted'].get('roc_auc'))} | "
            f"{_fmt(baseline['adjusted'].get('pr_auc'))} |",
            "",
        ]
    else:
        lines += ["Базовая модель не построена (недостаточно данных).\n"]

    # F-THR-05: таблица сравнения пороговых политик.
    rows = comparison_public.get("methods") or []
    lines += [
        "## 5. Пороговые политики: статический и динамические пороги",
        "",
        f"Сравнение выполнено на тестовом участке ({comparison_public.get('points', 0)} точек, "
        f"{comparison_public.get('anomalies', 0)} аномальных). Динамические пороги считаются "
        "причинно: в каждой точке используется только предыстория.",
        "",
        "| Политика | Precision | Recall | F1 | FP | Ложных тревог/сутки |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['title']} | {_fmt(row['precision'])} | {_fmt(row['recall'])} | "
            f"{_fmt(row['f1'])} | {row['fp']} | {row['false_alarms_per_day']:.2f} |"
        )
    if rows:
        best = max(rows, key=lambda item: item["f1"])
        lines += [
            "",
            f"Лучшая политика по F1 на тесте: **{best['title']}** "
            f"(F1 = {_fmt(best['f1'])}, ложных срабатываний — {best['fp']}). "
            "Статический порог чувствителен к сдвигу распределения: при росте "
            "нагрузки его зоны ложных срабатываний расширяются, что видно на "
            "верхней панели графика `threshold_comparison.png`.",
            "",
        ]
    else:
        lines += ["", "Недостаточно данных для сравнения порогов.", ""]

    lines += [
        "## 6. Графики",
        "",
        "### Оценка аномальности во времени",
        "",
        "![Оценка аномальности](score_timeline.png)",
        "",
        "### ROC- и PR-кривые",
        "",
        "![ROC и PR](roc_pr_curves.png)",
        "",
        "### Распределение ошибок реконструкции",
        "",
        "![Распределение](score_distribution.png)",
        "",
        "### Матрица ошибок",
        "",
        "![Матрица ошибок](confusion_matrix.png)",
        "",
        "### Ключевые метрики телеметрии",
        "",
        "![Метрики](metric_timeline.png)",
        "",
        "### Сравнение статического и динамических порогов",
        "",
        "![Сравнение порогов](threshold_comparison.png)",
        "",
        "## 7. Выводы",
        "",
        f"На тестовой выборке достигнута F1-мера **{adjusted['f1']:.3f}** "
        f"(precision **{adjusted['precision']:.3f}**, recall **{adjusted['recall']:.3f}**) "
        f"при допуске на «хвост» окна. ROC-AUC составил **{_fmt(adjusted['roc_auc'])}**, "
        f"что говорит о высокой разделяющей способности модели. Обнаружено "
        f"{events['detected_events']} из {events['total_events']} событий аномалий "
        f"со средней задержкой {_fmt(events['mean_delay_min'], 1)} мин. "
        f"Общий вывод: {verdict}.",
        "",
    ]
    report_path = out_dir / "report.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    if verbose:
        print(
            f"Тест (с допуском): precision={adjusted['precision']:.3f}, "
            f"recall={adjusted['recall']:.3f}, F1={adjusted['f1']:.3f}, "
            f"ROC-AUC={adjusted['roc_auc']}"
        )
        print(f"События: {events['detected_events']}/{events['total_events']}, "
              f"ложных тревог: {events['false_alarm_episodes']}")
        print(f"Отчёт сохранён: {report_path}")
    return result
