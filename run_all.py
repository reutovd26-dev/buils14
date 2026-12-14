#!/usr/bin/env python3
"""Запуск полного цикла работы системы одной командой.

Последовательность шагов:
    генерация телеметрии -> обучение автоэнкодера -> обнаружение аномалий
    -> расчёт метрик и построение отчёта -> (опционально) веб-дашборд.

Примеры:
    python run_all.py                      # полный цикл с параметрами по умолчанию
    python run_all.py --skip-generate      # использовать существующий CSV
    python run_all.py --skip-generate --skip-train --serve
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

from config import Config
from src.data import load_telemetry
from src.detect import load_model_bundle, run_detection, save_results
from src.evaluate import evaluate
from src.generator import describe, generate_telemetry
from src.train import train


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Полный цикл: данные -> обучение -> обнаружение -> отчёт"
    )
    parser.add_argument("--data", default=str(BASE_DIR / "data" / "telemetry.csv"), help="CSV с телеметрией")
    parser.add_argument("--days", type=int, default=21, help="длина генерируемого ряда, дней")
    parser.add_argument("--start", default="2026-11-16", help="начальная дата генерации")
    parser.add_argument("--service", default="orders-service", help="имя сервиса")
    parser.add_argument("--seed", type=int, default=42, help="seed генератора и обучения")
    parser.add_argument("--arch", choices=["mlp", "lstm"], default="mlp", help="архитектура")
    parser.add_argument("--window", type=int, default=30, help="длина окна, шагов")
    parser.add_argument("--epochs", type=int, default=100, help="число эпох обучения")
    parser.add_argument("--model", default=str(BASE_DIR / "models" / "model.pt"), help="путь к чекпоинту")
    parser.add_argument("--detections", default=str(BASE_DIR / "reports" / "detections.csv"), help="CSV с результатами")
    parser.add_argument("--reports", default=str(BASE_DIR / "reports"), help="папка отчётов")
    parser.add_argument("--skip-generate", action="store_true", help="не генерировать данные")
    parser.add_argument("--skip-train", action="store_true", help="не обучать модель")
    parser.add_argument("--skip-evaluate", action="store_true", help="не строить отчёт")
    parser.add_argument(
        "--baseline",
        action="store_true",
        help="обучить Isolation Forest для сравнения (больше памяти и времени)",
    )
    parser.add_argument("--serve", action="store_true", help="запустить дашборд после расчёта")
    parser.add_argument("--port", type=int, default=5000, help="порт дашборда")
    args = parser.parse_args()

    cfg = Config()
    cfg.arch = args.arch
    cfg.window = args.window
    cfg.epochs = args.epochs
    cfg.ensure_dirs()

    # 1. Данные -------------------------------------------------------------
    if not args.skip_generate:
        print(f"[1/4] Генерация телеметрии: {args.days} дн., сервис {args.service!r}")
        df = generate_telemetry(
            days=args.days, start=args.start, service=args.service, seed=args.seed
        )
        Path(args.data).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(args.data, index=False)
        print(describe(df))
    else:
        print(f"[1/4] Генерация пропущена, используется {args.data}")

    df = load_telemetry(args.data)
    print(f"Загружено {len(df)} точек телеметрии.")

    # 2. Обучение -----------------------------------------------------------
    if not args.skip_train:
        print(f"[2/4] Обучение: {args.arch}, окно {args.window}, эпох {args.epochs}")
        train(cfg, df, model_path=args.model)
        from export_onnx import export_onnx, verify

        onnx_path = Path(args.model).with_suffix(".onnx")
        meta_path = onnx_path.with_name(onnx_path.stem + "_onnx.json")
        bundle = load_model_bundle(args.model)
        meta = export_onnx(bundle, onnx_path, meta_path)
        diff = verify(bundle, meta, onnx_path, Path(args.data))
        print(f"Экспорт ONNX: {onnx_path} (max|Δ оценок| = {diff:.2e})")
    else:
        print(f"[2/4] Обучение пропущено, используется {args.model}")

    # 3. Обнаружение --------------------------------------------------------
    print("[3/4] Обнаружение аномалий")
    bundle = load_model_bundle(args.model)
    result, summary = run_detection(cfg, df, bundle)
    out_csv = Path(args.detections)
    save_results(result, summary, out_csv, out_csv.parent / "summary.json")
    print(
        f"Порог: {summary['threshold']:.6f} ({summary['threshold_method']}), "
        f"обнаружено точек: {summary['anomalies_predicted']}, "
        f"на тесте: {summary['test_predicted']} из {summary['test_true']}"
    )

    # 4. Отчёт --------------------------------------------------------------
    if not args.skip_evaluate:
        print("[4/4] Оценка качества и построение отчёта")
        evaluate(args.detections, Path(args.reports), run_baseline=args.baseline)
    else:
        print("[4/4] Оценка пропущена")

    print(f"\nГотово. Результаты: {out_csv}, отчёт: {Path(args.reports) / 'report.md'}")
    if args.serve:
        print(f"Запуск дашборда на http://localhost:{args.port}")
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve().parent / "web" / "app.py"),
                "--data",
                str(out_csv),
                "--model",
                str(args.model),
                "--port",
                str(args.port),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
