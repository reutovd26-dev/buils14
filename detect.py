#!/usr/bin/env python3
"""Обнаружение аномалий обученным автоэнкодером.

Порог может быть статическим (``--threshold auto|quantile|0.8``) или
динамическим (``--threshold-method rolling_stats|ewma|rolling_quantile``).
Отчёт о дрейфе сохраняется в ``reports/drift.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import Config
from src.data import load_telemetry
from src.detect import load_model_bundle, run_detection, save_results
from src.threshold import METHODS, ThresholdSettings


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Обнаружение аномалий")
    parser.add_argument(
        "--data", default=str(BASE_DIR / "data" / "telemetry.csv"), help="CSV с телеметрией"
    )
    parser.add_argument(
        "--model", default=str(BASE_DIR / "models" / "model.pt"), help="чекпоинт модели"
    )
    parser.add_argument(
        "--threshold",
        default=None,
        help="auto | quantile | числовое значение статического порога",
    )
    parser.add_argument(
        "--threshold-method",
        choices=METHODS,
        default=None,
        help="метод порога: static, rolling_stats, ewma, rolling_quantile",
    )
    parser.add_argument(
        "--threshold-window",
        type=int,
        default=None,
        help="окно динамического порога, точек (по умолчанию 1440)",
    )
    parser.add_argument(
        "--threshold-k",
        type=float,
        default=None,
        help="коэффициент k в μ + k·σ (по умолчанию 3.0)",
    )
    parser.add_argument(
        "--threshold-alpha",
        type=float,
        default=None,
        help="коэффициент сглаживания EWMA (по умолчанию 0.05)",
    )
    parser.add_argument(
        "--threshold-quantile",
        type=float,
        default=None,
        help="квантиль для quantile/rolling_quantile (по умолчанию 0.995)",
    )
    parser.add_argument(
        "--threshold-min-periods",
        type=int,
        default=None,
        help="минимум точек для оценки статистики порога",
    )
    parser.add_argument(
        "--no-drift", action="store_true", help="не рассчитывать отчёт о дрейфе"
    )
    parser.add_argument(
        "--drift-out",
        default=str(BASE_DIR / "reports" / "drift.json"),
        help="куда сохранить отчёт о дрейфе",
    )
    parser.add_argument(
        "--out",
        default=str(BASE_DIR / "reports" / "detections.csv"),
        help="CSV с результатами",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    cfg = Config()
    cfg.ensure_dirs()

    if args.threshold_method:
        cfg.threshold_method = args.threshold_method
    if args.threshold_window is not None:
        cfg.threshold_window = args.threshold_window
    if args.threshold_k is not None:
        cfg.threshold_k_sigma = args.threshold_k
    if args.threshold_alpha is not None:
        cfg.threshold_alpha = args.threshold_alpha
    if args.threshold_quantile is not None:
        cfg.threshold_quantile = args.threshold_quantile
    if args.threshold_min_periods is not None:
        cfg.threshold_min_periods = args.threshold_min_periods
    settings = ThresholdSettings.from_config(cfg)

    threshold_mode = None
    threshold_value = None
    if args.threshold:
        lowered = args.threshold.lower()
        if lowered in ("auto", "quantile"):
            threshold_mode = lowered
        else:
            threshold_value = float(args.threshold)

    df = load_telemetry(args.data)
    bundle = load_model_bundle(args.model)
    result, summary = run_detection(
        cfg,
        df,
        bundle,
        threshold_mode=threshold_mode,
        threshold_value=threshold_value,
        threshold_settings=settings,
        detect_drift=not args.no_drift,
    )

    out_csv = Path(args.out)
    out_json = out_csv.parent / "summary.json"
    save_results(result, summary, out_csv, out_json)

    drift = summary.get("drift") or {}
    if drift:
        drift_path = Path(args.drift_out)
        drift_path.parent.mkdir(parents=True, exist_ok=True)
        drift_path.write_text(
            json.dumps(drift, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    print(
        f"Порог: {summary['threshold']:.6f} ({summary['threshold_method']})\n"
        f"Всего точек: {summary['total_points']}, "
        f"истинных аномалий: {summary['anomalies_true']}, "
        f"обнаружено: {summary['anomalies_predicted']}\n"
        f"Тест: {summary['test_points']} точек, "
        f"истинных аномалий: {summary['test_true']}, "
        f"обнаружено: {summary['test_predicted']}"
    )
    if drift:
        metrics = drift.get("metrics", {})
        print(
            f"Дрейф: severity={drift.get('severity')}, "
            f"PSI={metrics.get('psi')}, p={metrics.get('ks_pvalue')}"
        )
        print(f"Рекомендация: {drift.get('recommendation')}")
    print(f"Результаты: {out_csv}\nСводка: {out_json}")
    if drift:
        print(f"Дрейф: {args.drift_out}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
