#!/usr/bin/env python3
"""Экспорт обученного автоэнкодера в ONNX для настольного приложения.

Настольная версия (``desktop_app.py``) работает без PyTorch: модель
исполняется через ONNX Runtime. Этот скрипт создаёт пару файлов
``models/model.onnx`` + ``models/model_onnx.json`` из чекпоинта ``model.pt``
и проверяет, что оценки аномальности совпадают с исходной моделью.

Запуск:
    python export_onnx.py
    python export_onnx.py --model models/lstm.pt --out models/lstm.onnx --meta models/lstm_onnx.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

import numpy as np
import torch

from src.data import ALL_FEATURES, add_time_features, load_telemetry
from src.detect import compute_scores, load_model_bundle
from src.services import normalize_service, service_paths


def export_onnx(bundle: dict, out_path: Path, meta_path: Path) -> dict:
    """Сохраняет модель в ONNX и метаданные (окно, признаки, масштабирование)."""
    model = bundle["model"].eval()
    arch = bundle["arch"]
    window = int(bundle["window"])
    n_features = len(ALL_FEATURES)

    if arch == "mlp":
        dummy = torch.randn(1, window * n_features)
    else:
        dummy = torch.randn(1, window, n_features)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(out_path),
        input_names=["input"],
        output_names=["reconstruction"],
        dynamic_axes={"input": {0: "batch"}, "reconstruction": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    meta = {
        "arch": arch,
        "window": window,
        "latent_dim": int(bundle["latent_dim"]),
        "features": list(ALL_FEATURES),
        "mean": bundle["scaler"].mean_.tolist(),
        "scale": bundle["scaler"].scale_.tolist(),
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return meta


def onnx_scores(df, meta: dict, out_path: Path, batch_size: int = 512) -> np.ndarray:
    """Оценки аномальности через ONNX Runtime (тот же алгоритм, что в desktop_app)."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    window = int(meta["window"])
    n_features = len(ALL_FEATURES)
    values = df[ALL_FEATURES].to_numpy(dtype=np.float64)
    scores = np.full(len(df), np.nan)
    n_windows = len(values) - window + 1
    if n_windows <= 0:
        return scores

    mean = np.asarray(meta["mean"], dtype=np.float64)
    scale = np.asarray(meta["scale"], dtype=np.float64)
    scaled = np.clip((values - mean) / scale, -8.0, 8.0).astype(np.float32)
    windows = np.lib.stride_tricks.sliding_window_view(
        scaled, (window, n_features)
    )[:, 0]
    if meta["arch"] == "mlp":
        windows = windows.reshape(n_windows, window * n_features)

    out = np.empty(n_windows, dtype=np.float64)
    for start in range(0, n_windows, batch_size):
        end = min(start + batch_size, n_windows)
        batch = np.ascontiguousarray(windows[start:end])
        recon = session.run(None, {input_name: batch})[0]
        out[start:end] = ((recon - batch) ** 2).mean(axis=(1, 2) if meta["arch"] != "mlp" else 1)
    scores[window - 1 :] = out
    return scores


def verify(bundle: dict, meta: dict, out_path: Path, data_path: Path, tolerance: float = 1e-4) -> float:
    """Сравнивает оценки torch и ONNX на реальном ряде; возвращает макс. расхождение."""
    df = load_telemetry(data_path)
    if len(df) > 4000:
        df = df.iloc[-4000:].reset_index(drop=True)
    df = add_time_features(df)
    torch_scores = compute_scores(df, bundle)
    ort_scores = onnx_scores(df, meta, out_path)
    mask = np.isfinite(torch_scores) & np.isfinite(ort_scores)
    if not mask.any():
        raise RuntimeError("Не удалось сравнить модели: нет точек с оценками")
    diff = float(np.max(np.abs(torch_scores[mask] - ort_scores[mask])))
    if diff > tolerance:
        raise RuntimeError(
            f"Оценки ONNX расходятся с PyTorch: max|Δ| = {diff:.6g} > {tolerance:.6g}"
        )
    return diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Экспорт модели в ONNX")
    parser.add_argument(
        "--service",
        default=None,
        help="имя сервиса: пути по умолчанию берутся из models/{service}/ (F-MSV-05)",
    )
    parser.add_argument("--model", default=None, help="чекпоинт PyTorch")
    parser.add_argument("--out", default=None, help="файл ONNX")
    parser.add_argument("--meta", default=None, help="метаданные ONNX")
    parser.add_argument("--data", default=str(BASE_DIR / "data" / "telemetry.csv"), help="ряд для верификации")
    parser.add_argument("--no-verify", action="store_true", help="пропустить верификацию")
    args = parser.parse_args()

    service = None
    if args.service:
        try:
            service = normalize_service(args.service)
        except ValueError as exc:
            parser.error(str(exc))
    if service is not None:
        paths = service_paths(BASE_DIR / "models", service)
        default_model, default_out, default_meta = paths.checkpoint, paths.onnx, paths.onnx_meta
    else:
        default_model = BASE_DIR / "models" / "model.pt"
        default_out = BASE_DIR / "models" / "model.onnx"
        default_meta = BASE_DIR / "models" / "model_onnx.json"
    model_arg = args.model if args.model is not None else str(default_model)
    out_arg = args.out if args.out is not None else str(default_out)
    meta_arg = args.meta if args.meta is not None else str(default_meta)

    bundle = load_model_bundle(model_arg)
    out_path, meta_path = Path(out_arg), Path(meta_arg)
    meta = export_onnx(bundle, out_path, meta_path)
    if service is not None:
        meta = {**meta, "service": service}
        meta_path.write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(f"Экспортировано: {out_path} ({meta['arch']}, окно {meta['window']})")
    print(f"Метаданные: {meta_path}")

    if not args.no_verify:
        data_path = Path(args.data)
        if not data_path.exists():
            print(f"Верификация пропущена: нет файла {data_path}")
            return
        diff = verify(bundle, meta, out_path, data_path)
        print(f"Верификация пройдена: max|Δ оценок| = {diff:.2e}")


if __name__ == "__main__":
    main()
