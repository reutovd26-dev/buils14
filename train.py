#!/usr/bin/env python3
"""Обучение автоэнкодера на телеметрии.

F-MSV-05: флаг --service обучает сервис-специфичную модель и сохраняет её
в models/{service}/model.pt (+ метаданные и train_info.json рядом).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

from config import Config
from src.data import load_telemetry
from src.services import ensure_service_dir, normalize_service
from src.train import train


def main() -> None:
    parser = argparse.ArgumentParser(description="Обучение автоэнкодера")
    parser.add_argument("--data", default=str(BASE_DIR / "data" / "telemetry.csv"), help="CSV с телеметрией")
    parser.add_argument("--arch", choices=["mlp", "lstm"], default=None)
    parser.add_argument("--window", type=int, default=None)
    parser.add_argument("--latent-dim", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument(
        "--service",
        default=None,
        help="имя сервиса: модель сохраняется в models/{service}/, данные фильтруются по столбцу service (F-MSV-05)",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="путь к чекпоинту (по умолчанию models/model.pt или models/{service}/model.pt)",
    )
    args = parser.parse_args()

    service = None
    if args.service:
        try:
            service = normalize_service(args.service)
        except ValueError as exc:
            parser.error(str(exc))

    cfg = Config()
    if args.arch:
        cfg.arch = args.arch
    if args.window:
        cfg.window = args.window
    if args.latent_dim:
        cfg.latent_dim = args.latent_dim
    if args.epochs:
        cfg.epochs = args.epochs
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.lr is not None:
        cfg.lr = args.lr
    if args.dropout is not None:
        cfg.dropout = args.dropout

    cfg.ensure_dirs()
    if args.out is not None:
        out_path = Path(args.out)
    elif service is not None:
        out_path = ensure_service_dir(cfg.model_dir, service).checkpoint
    else:
        out_path = cfg.model_dir / "model.pt"

    df = load_telemetry(args.data)
    print(f"Загружено {len(df)} точек телеметрии из {args.data}")
    if service is not None and "service" in df.columns:
        total = len(df)
        df = df[df["service"].astype(str) == service]
        if df.empty:
            parser.error(
                f"В данных нет строк сервиса «{service}» (всего {total} точек)"
            )
        print(f"Сервис «{service}»: {len(df)} из {total} точек")
    train(cfg, df, model_path=out_path)

    if service is not None:
        # помечаем train_info.json именем сервиса (реестр F-MSV-01)
        info_path = out_path.parent / "train_info.json"
        try:
            info = json.loads(info_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            info = {}
        info["service"] = service
        info_path.write_text(
            json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Сервис-специфичная модель: {out_path}")


if __name__ == "__main__":
    main()
