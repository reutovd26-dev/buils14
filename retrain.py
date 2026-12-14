#!/usr/bin/env python3
"""CLI автоматического переобучения модели (F-RET-01..05).

Формирует выборку из последних N дней, обучает модель-кандидат с ранней
остановкой, сравнивает F1 с текущей моделью и атомарно заменяет чекпоинт
только при улучшении не менее 1 %. После замены модель экспортируется в
ONNX и сохраняется в истории версий.

Запуск:
    python retrain.py                       # данные по умолчанию, 7 дней
    python retrain.py --days 14 --data data/telemetry.csv
    python retrain.py --json                # отчёт в JSON на stdout
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import Config  # noqa: E402
from src.data import load_telemetry  # noqa: E402
from src.retrain import RetrainConfig, run_retrain  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Автоматическое переобучение автоэнкодера на свежих данных"
    )
    parser.add_argument(
        "--data",
        default=str(BASE_DIR / "data" / "telemetry.csv"),
        help="CSV с телеметрией и разметкой",
    )
    parser.add_argument(
        "--days", type=int, default=7, help="сколько последних дней использовать"
    )
    parser.add_argument(
        "--min-improvement",
        type=float,
        default=0.01,
        help="минимальный относительный прирост F1 (по умолчанию 0.01 = 1%%)",
    )
    parser.add_argument(
        "--holdout-frac",
        type=float,
        default=0.2,
        help="доля выборки под контрольную оценку",
    )
    parser.add_argument(
        "--model",
        default=str(BASE_DIR / "models" / "model.pt"),
        help="путь к рабочей модели",
    )
    parser.add_argument(
        "--history-dir",
        default=str(BASE_DIR / "models" / "history"),
        help="каталог истории версий",
    )
    parser.add_argument(
        "--json", action="store_true", help="напечатать отчёт в JSON"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config()
    try:
        df = load_telemetry(args.data)
    except (OSError, ValueError) as exc:
        print(f"Ошибка загрузки данных: {exc}", file=sys.stderr)
        return 1

    settings = RetrainConfig(
        days=args.days,
        holdout_frac=args.holdout_frac,
        min_f1_improvement=args.min_improvement,
        model_path=Path(args.model),
        history_dir=Path(args.history_dir),
    )

    def progress(stage: str, fraction: float, message: str, extra: dict) -> None:
        if not args.json:
            bar = "#" * int(fraction * 30)
            print(f"\r[{stage:<9}] {fraction:5.1%} |{bar:<30}| {message}", end="")
            if stage == "done":
                print()

    try:
        report = run_retrain(cfg, df, settings=settings, progress=progress)
    except (ValueError, OSError) as exc:
        if not args.json:
            print()
        print(f"Ошибка переобучения: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
    else:
        decision = (
            "модель обновлена"
            if report["replaced"]
            else "улучшение ниже порога, модель сохранена"
        )
        print(
            f"F1: {report['f1_old']:.4f} → {report['f1_new']:.4f} "
            f"({report['f1_gain']:+.4f}); {decision}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
