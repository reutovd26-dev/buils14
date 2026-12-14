"""Экспорт ONNX: файлы создаются, оценки совпадают с PyTorch."""
from __future__ import annotations

from pathlib import Path

import pytest

from config import Config
from export_onnx import export_onnx, verify
from src.detect import load_model_bundle
from src.generator import generate_telemetry
from src.train import train


@pytest.fixture(scope="module")
def small_model(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("onnx")
    df = generate_telemetry(days=2, start="2026-01-01", seed=7)
    data_path = tmp / "telemetry.csv"
    df.to_csv(data_path, index=False)
    cfg = Config()
    cfg.window = 10
    cfg.epochs = 2
    cfg.model_dir = tmp
    cfg.report_dir = tmp / "reports"
    cfg.data_dir = tmp / "data"
    cfg.ensure_dirs()
    train(cfg, df, model_path=tmp / "model.pt", verbose=False)
    return tmp, data_path


def test_export_mlp_matches_torch(small_model) -> None:
    tmp, data_path = small_model
    bundle = load_model_bundle(tmp / "model.pt")
    out, meta_path = tmp / "model.onnx", tmp / "model_onnx.json"
    meta = export_onnx(bundle, out, meta_path)
    assert out.exists() and meta_path.exists()
    assert meta["arch"] == "mlp"
    assert meta["window"] == 10
    assert len(meta["mean"]) == len(meta["features"])
    diff = verify(bundle, meta, out, data_path)
    assert diff < 1e-4


def test_export_lstm_matches_torch(tmp_path: Path) -> None:
    ort = pytest.importorskip("onnxruntime")
    df = generate_telemetry(days=1, start="2026-02-01", seed=3)
    data_path = tmp_path / "telemetry.csv"
    df.to_csv(data_path, index=False)
    cfg = Config()
    cfg.arch = "lstm"
    cfg.window = 8
    cfg.epochs = 1
    cfg.model_dir = tmp_path
    cfg.report_dir = tmp_path / "reports"
    cfg.data_dir = tmp_path / "data"
    cfg.ensure_dirs()
    train(cfg, df, model_path=tmp_path / "lstm.pt", verbose=False)
    bundle = load_model_bundle(tmp_path / "lstm.pt")
    out, meta_path = tmp_path / "lstm.onnx", tmp_path / "lstm_onnx.json"
    meta = export_onnx(bundle, out, meta_path)
    assert meta["arch"] == "lstm"
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape[1:] == [8, len(meta["features"])]
    diff = verify(bundle, meta, out, data_path)
    assert diff < 1e-4
