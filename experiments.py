#!/usr/bin/env python3
"""Сравнение архитектур автоэнкодера (MLP и LSTM) на одном разбиении.

Для каждой архитектуры обучается своя модель, выполняется обнаружение и
расчёт метрик. Каждая архитектура запускается в отдельном процессе, чтобы
не накапливать память между экспериментами.

Результаты сохраняются в ``reports/experiments``:

* ``experiments.csv`` — сводная таблица метрик;
* ``experiments.png`` — столбчатая диаграмма;
* ``<arch>/`` — детекции, метрики и отчёт по каждой архитектуре.

Пример:
    python experiments.py --epochs 40
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


def run_single(arch: str, args: argparse.Namespace) -> dict:
    """Обучает одну архитектуру и возвращает метрики (запускается в подпроцессе)."""
    # Импорты внутри функции: родительский процесс не должен держать
    # в памяти PyTorch и matplotlib, пока работают дочерние процессы.
    from config import Config
    from src.data import load_telemetry
    from src.detect import load_model_bundle, run_detection, save_results
    from src.evaluate import evaluate
    from src.train import train

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = load_telemetry(args.data)

    arch_dir = out_dir / arch
    arch_dir.mkdir(parents=True, exist_ok=True)

    cfg = Config()
    cfg.arch = arch
    cfg.window = args.window
    cfg.epochs = args.epochs
    cfg.model_dir = arch_dir
    cfg.report_dir = arch_dir
    cfg.ensure_dirs()

    model_path = arch_dir / "model.pt"
    train(cfg, df, model_path=model_path)

    bundle = load_model_bundle(model_path)
    result, summary = run_detection(cfg, df, bundle)
    det_csv = arch_dir / "detections.csv"
    save_results(result, summary, det_csv, arch_dir / "summary.json")
    metrics = evaluate(det_csv, arch_dir, verbose=False, run_baseline=False)

    payload = {
        "arch": arch,
        "window": args.window,
        "epochs": args.epochs,
        "parameters": int(sum(p.numel() for p in bundle["model"].parameters())),
        "threshold": summary["threshold"],
        "f1": metrics["adjusted"]["f1"],
        "precision": metrics["adjusted"]["precision"],
        "recall": metrics["adjusted"]["recall"],
        "roc_auc": metrics["adjusted"]["roc_auc"],
        "pr_auc": metrics["adjusted"]["pr_auc"],
        "detection_rate": metrics["events"]["detection_rate"],
        "mean_delay_min": metrics["events"]["mean_delay_min"],
        "false_alarms": metrics["events"]["false_alarm_episodes"],
    }
    with open(arch_dir / "metrics_summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Сравнение архитектур автоэнкодера")
    parser.add_argument("--data", default=str(BASE_DIR / "data" / "telemetry.csv"), help="CSV с телеметрией")
    parser.add_argument("--epochs", type=int, default=40, help="число эпох обучения")
    parser.add_argument("--window", type=int, default=30, help="длина окна")
    parser.add_argument("--out-dir", default=str(BASE_DIR / "reports" / "experiments"), help="папка результатов")
    parser.add_argument(
        "--architectures",
        nargs="+",
        choices=["mlp", "lstm"],
        default=["mlp", "lstm"],
        help="сравниваемые архитектуры",
    )
    parser.add_argument(
        "--only",
        choices=["mlp", "lstm"],
        help=argparse.SUPPRESS,  # внутренний параметр для дочернего процесса
    )
    args = parser.parse_args()

    if args.only:
        run_single(args.only, args)
        return

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []

    for arch in args.architectures:
        print(f"\n=== Архитектура: {arch} ===", flush=True)
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--only",
            arch,
            "--data",
            args.data,
            "--epochs",
            str(args.epochs),
            "--window",
            str(args.window),
            "--out-dir",
            str(out_dir),
        ]
        subprocess.run(command, check=True)
        with open(out_dir / arch / "metrics_summary.json", encoding="utf-8") as f:
            rows.append(json.load(f))

    import pandas as pd

    table = pd.DataFrame(rows)
    table_path = out_dir / "experiments.csv"
    table.to_csv(table_path, index=False)
    print("\nСводная таблица:")
    print(table.to_string(index=False))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    metrics_to_plot = ["f1", "precision", "recall", "roc_auc", "pr_auc"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    x = range(len(table))
    width = 0.8 / len(metrics_to_plot)
    for i, metric in enumerate(metrics_to_plot):
        values = table[metric].astype(float)
        ax.bar([pos + i * width for pos in x], values, width, label=metric.upper())
    ax.set_xticks([pos + width * (len(metrics_to_plot) - 1) / 2 for pos in x])
    ax.set_xticklabels(table["arch"])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Значение метрики")
    ax.set_title("Сравнение архитектур автоэнкодера")
    ax.legend(ncol=len(metrics_to_plot), fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_dir / "experiments.png", dpi=150)
    plt.close(fig)
    print(f"\nДиаграмма: {out_dir / 'experiments.png'}")


if __name__ == "__main__":
    main()
