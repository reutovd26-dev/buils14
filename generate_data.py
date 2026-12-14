#!/usr/bin/env python3
"""Генерация синтетической телеметрии для демонстрации и экспериментов."""
from __future__ import annotations

import argparse
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

from src.generator import describe, generate_telemetry


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Генератор телеметрии программной системы с аномалиями"
    )
    parser.add_argument("--days", type=int, default=21, help="длина ряда в днях")
    parser.add_argument("--start", default="2026-11-16", help="начальная дата")
    parser.add_argument(
        "--service", default="orders-service", help="имя сервиса (для дашборда)"
    )
    parser.add_argument("--seed", type=int, default=42, help="seed генератора")
    parser.add_argument(
        "--out", default=str(BASE_DIR / "data" / "telemetry.csv"), help="путь к итоговому CSV"
    )
    args = parser.parse_args()

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df = generate_telemetry(
        days=args.days, start=args.start, service=args.service, seed=args.seed
    )
    df.to_csv(args.out, index=False)
    print(f"Данные сохранены: {args.out}")
    print(describe(df))


if __name__ == "__main__":
    main()
