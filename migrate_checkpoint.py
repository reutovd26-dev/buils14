#!/usr/bin/env python3
"""Миграция старого чекпоинта model.pt в безопасный формат (тензоры + JSON)."""
from __future__ import annotations

import argparse
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

import torch

from src.checkpoint import save_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Миграция чекпоинта в безопасный формат")
    parser.add_argument("--model", default=str(BASE_DIR / "models" / "model.pt"), help="путь к model.pt")
    args = parser.parse_args()
    path = Path(args.model)
    if not path.exists():
        raise SystemExit(f"Файл не найден: {path}")
    bundle = torch.load(path, map_location="cpu", weights_only=False)
    save_checkpoint(bundle, path)
    print(f"Мигрировано: {path} (+ {path.stem}_meta.json)")


if __name__ == "__main__":
    main()
