"""Безопасный формат чекпоинта: тензоры (weights_only=True) + JSON-метаданные."""
from __future__ import annotations

import json
from pathlib import Path

import torch

META_SUFFIX = "_meta.json"


def save_checkpoint(bundle: dict, model_path: Path) -> None:
    """Сохраняет тензоры отдельным файлом, а метаданные — рядом в JSON.

    Такой файл загружается через ``torch.load(..., weights_only=True)`` и не
    выполняет произвольный pickle-код при подмене модели.
    """
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tensors = {"state_dict": {k: v.cpu() for k, v in bundle["state_dict"].items()}}
    torch.save(tensors, model_path)
    meta = {k: v for k, v in bundle.items() if k not in ("state_dict", "model", "scaler")}
    meta["scaler"] = bundle["scaler"].to_dict() if hasattr(bundle["scaler"], "to_dict") else bundle["scaler"]
    with open(model_path.with_name(model_path.stem + META_SUFFIX), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def load_checkpoint(path: Path) -> dict:
    """Загружает безопасный чекпоинт; старый pickle — с явным предупреждением."""
    path = Path(path)
    meta_path = path.with_name(path.stem + META_SUFFIX)
    if meta_path.exists():
        data = torch.load(path, map_location="cpu", weights_only=True)
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        return {**meta, "state_dict": data["state_dict"]}
    import warnings

    warnings.warn(
        "Legacy checkpoint: weights_only=False (pickle). Выполните migrate_checkpoint.py.",
        stacklevel=2,
    )
    return torch.load(path, map_location="cpu", weights_only=False)
