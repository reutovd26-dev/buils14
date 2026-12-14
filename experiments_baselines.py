#!/usr/bin/env python
"""Сравнение автоэнкодера с классическими baseline-моделями (IF, OCSVM).

Глава 3.1 пояснительной записки требует обосновать выбор автоэнкодера
сравнением с Isolation Forest и One-Class SVM на собственных данных.
Скрипт обучает обе базовые модели на тех же окнах, что и автоэнкодер,
и оценивает их по единому протоколу: порог подбирается по F1 на
валидационной выборке, метрики считаются в строгом режиме и с допуском
на «хвост» окна.

Результаты сохраняются в ``reports/baselines``:

* ``comparison.json`` — метрики всех моделей;
* ``comparison.md`` — таблица для пояснительной записки.

Пример::

    python experiments_baselines.py --window 30
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent


def _point_scores(win_scores: np.ndarray, n: int, window: int) -> np.ndarray:
    """Развернуть оценки окон в оценки точек (окно заканчивается в точке)."""
    scores = np.full(n, np.nan)
    scores[window - 1 :] = win_scores
    return scores


def _metrics_for_part(
    scores: np.ndarray,
    labels: np.ndarray,
    timestamps: pd.Series,
    threshold: float,
    window: int,
) -> dict:
    """Строгие и «с допуском» метрики по точкам одной выборки."""
    from src.evaluate import adjusted_point_metrics, classification_metrics
    from src.metrics import event_metrics

    pred = (np.isfinite(scores) & (scores >= threshold)).astype(int)
    strict = classification_metrics(labels, pred, np.nan_to_num(scores, nan=0.0))
    tmp = pd.DataFrame(
        {
            "timestamp": timestamps.to_numpy(),
            "is_anomaly": labels,
            "is_anomaly_pred": pred,
            "score": scores,
        }
    )
    adjusted = adjusted_point_metrics(tmp, window)
    strict["threshold"] = float(threshold)
    return {"strict": strict, "adjusted": adjusted, "events": event_metrics(tmp, window)}


def _ocsvm_baseline(df: pd.DataFrame, window: int, max_train: int, seed: int) -> dict:
    """One-Class SVM (RBF) на тех же окнах, что и автоэнкодер."""
    from sklearn.svm import OneClassSVM

    from src.data import ALL_FEATURES, WindowScaler, build_windows

    train = df[df["split"] == "train"]
    train_normal = train[train["is_anomaly"] == 0]
    X_train = build_windows(train_normal[ALL_FEATURES].to_numpy(dtype=np.float64), window)
    if len(X_train) == 0:
        raise RuntimeError("Нет нормальных train-окон для OCSVM")

    scaler = WindowScaler().fit(X_train)
    X_train = scaler.transform(X_train).reshape(len(X_train), -1)

    rng = np.random.default_rng(seed)
    if len(X_train) > max_train:
        idx = rng.choice(len(X_train), size=max_train, replace=False)
        X_train = X_train[idx]

    model = OneClassSVM(kernel="rbf", nu=0.05, gamma="scale", cache_size=512)
    model.fit(X_train)

    def scores_for(part: pd.DataFrame) -> np.ndarray:
        X = build_windows(part[ALL_FEATURES].to_numpy(dtype=np.float64), window)
        if len(X) == 0:
            return np.full(len(part), np.nan)
        X = scaler.transform(X).reshape(len(X), -1)
        return _point_scores(-model.decision_function(X), len(part), window)

    val = df[df["split"] == "val"]
    test = df[df["split"] == "test"]
    val_scores = scores_for(val)
    test_scores = scores_for(test)

    from src.evaluate import _best_f1_threshold

    val_labels = val["is_anomaly"].to_numpy(dtype=np.int64)
    mask = np.isfinite(val_scores)
    if mask.sum() and val_labels[mask].sum():
        threshold, _ = _best_f1_threshold(val_scores[mask], val_labels[mask])
    else:
        threshold = float(np.nanquantile(val_scores, 0.995))

    result = _metrics_for_part(
        test_scores,
        test["is_anomaly"].to_numpy(dtype=np.int64),
        test["timestamp"],
        threshold,
        window,
    )
    result["threshold"] = float(threshold)
    result["train_windows"] = int(len(X_train))
    return result


def _isolation_forest(df: pd.DataFrame, window: int) -> dict | None:
    """Isolation Forest через штатную реализацию src/evaluate.py."""
    from src.evaluate import _isolation_forest_baseline

    return _isolation_forest_baseline(df, window)


def _autoencoder_metrics(report_dir: Path) -> dict | None:
    """Метрики уже обученного автоэнкодера из reports/metrics.json."""
    path = report_dir / "metrics.json"
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as handle:
        data = json.load(handle)
    return {
        "strict": data.get("strict"),
        "adjusted": data.get("adjusted"),
        "events": data.get("events"),
    }


def _row(name: str, metrics: dict | None) -> dict:
    if not metrics:
        return {"model": name, "available": False}
    strict = metrics.get("strict") or {}
    adjusted = metrics.get("adjusted") or {}
    events = metrics.get("events") or {}
    return {
        "model": name,
        "available": True,
        "precision": adjusted.get("precision"),
        "recall": adjusted.get("recall"),
        "f1": adjusted.get("f1"),
        "roc_auc": adjusted.get("roc_auc"),
        "pr_auc": adjusted.get("pr_auc"),
        "strict_f1": strict.get("f1"),
        "threshold": metrics.get("threshold"),
        "detection_rate": events.get("detection_rate"),
        "mean_delay_min": events.get("mean_delay_min"),
        "false_alarms": events.get("false_alarm_episodes"),
    }


def render_markdown(rows: list[dict], window: int, points: int) -> str:
    lines = [
        "# Сравнение автоэнкодера с классическими моделями",
        "",
        f"Окно: {window} точек. Оценка на тестовой выборке ({points} точек), "
        "режим «с допуском» на хвост окна.",
        "",
        "| Модель | Precision | Recall | F1 | ROC-AUC | PR-AUC | Обнаружено | "
        "Задержка, мин | Ложных тревог |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if not row.get("available"):
            lines.append(f"| {row['model']} | — | — | — | — | — | — | — | — |")
            continue
        delay = row["mean_delay_min"]
        lines.append(
            (
                "| {model} | {p:.3f} | {r:.3f} | {f1:.3f} | {roc:.3f} | {pr:.3f} | "
                "{det:.0%} | {delay} | {fa} |"
            ).format(
                model=row["model"],
                p=row["precision"],
                r=row["recall"],
                f1=row["f1"],
                roc=row["roc_auc"],
                pr=row["pr_auc"],
                det=row["detection_rate"] or 0.0,
                delay="—" if delay is None else f"{delay:.1f}",
                fa=row["false_alarms"],
            )
        )
    lines += [
        "",
        "Порог каждой модели подбирается по F1 на валидационной выборке;",
        "метрики всех моделей считаются по единому протоколу.",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Сравнение автоэнкодера с IF и OCSVM")
    parser.add_argument("--data", default=str(BASE_DIR / "data" / "telemetry.csv"))
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--max-train", type=int, default=3000, help="подвыборка окон для OCSVM")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=str(BASE_DIR / "reports" / "baselines"))
    parser.add_argument("--skip-if", action="store_true", help="не обучать Isolation Forest")
    parser.add_argument("--skip-ocsvm", action="store_true", help="не обучать OCSVM")
    args = parser.parse_args(argv)

    from config import Config
    from src.data import load_telemetry, split_time

    cfg = Config()
    df = load_telemetry(args.data)
    df = split_time(df, cfg.train_frac, cfg.val_frac)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    auto = _autoencoder_metrics(BASE_DIR / "reports")
    rows.append(_row("Автоэнкодер (MLP)", auto))

    if not args.skip_if:
        rows.append(_row("Isolation Forest", _isolation_forest(df, args.window)))
    if not args.skip_ocsvm:
        rows.append(
            _row("One-Class SVM", _ocsvm_baseline(df, args.window, args.max_train, args.seed))
        )

    test = df[df["split"] == "test"]
    payload = {
        "window": args.window,
        "test_points": int(len(test)),
        "test_anomalies": int(test["is_anomaly"].sum()),
        "models": rows,
    }
    (out_dir / "comparison.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / "comparison.md").write_text(
        render_markdown(rows, args.window, len(test)) + "\n", encoding="utf-8"
    )
    print(render_markdown(rows, args.window, len(test)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
