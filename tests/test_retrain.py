"""Тесты модуля автоматического переобучения (F-RET-01..05)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from config import Config
from src.generator import generate_telemetry
from src.retrain import (
    RetrainConfig,
    _is_improvement,
    build_retrain_sample,
    load_history,
    run_retrain,
)


def _small_config(tmp_path: Path) -> Config:
    return Config(
        data_dir=tmp_path / "data",
        model_dir=tmp_path / "models",
        report_dir=tmp_path / "reports",
        window=15,
        arch="mlp",
        hidden_dims=(16, 8),
        latent_dim=4,
        epochs=3,
        batch_size=64,
        patience=2,
        val_fraction=0.2,
        seed=7,
    )


def _frame(days: int = 1, seed: int = 1) -> pd.DataFrame:
    return generate_telemetry(days=days, seed=seed)


# ---------------------------------------------------------------------------
# F-RET-01: выборка из последних N дней
# ---------------------------------------------------------------------------


def test_build_retrain_sample_takes_last_days() -> None:
    df = _frame(days=3)
    sample = build_retrain_sample(df, days=1)
    assert 1440 <= len(sample) <= 1441  # граница включительная
    assert sample["timestamp"].max() == df["timestamp"].max()
    assert sample["timestamp"].min() >= df["timestamp"].max() - pd.Timedelta(days=1)


def test_build_retrain_sample_respects_min_rows() -> None:
    df = _frame(days=1)
    with pytest.raises(ValueError, match="Недостаточно данных"):
        build_retrain_sample(df, days=1, min_rows=10_000)


def test_build_retrain_sample_requires_timestamp() -> None:
    with pytest.raises(ValueError, match="timestamp"):
        build_retrain_sample(pd.DataFrame({"cpu_percent": [1.0]}), days=1)


# ---------------------------------------------------------------------------
# F-RET-03: критерий улучшения F1
# ---------------------------------------------------------------------------


def test_is_improvement_relative_threshold() -> None:
    assert _is_improvement(0.50, 0.505, 0.01) is True
    assert _is_improvement(0.50, 0.504, 0.01) is False
    assert _is_improvement(0.50, 0.49, 0.01) is False
    # при нулевой старой F1 любое положительное улучшение считается успехом
    assert _is_improvement(0.0, 0.01, 0.01) is True


# ---------------------------------------------------------------------------
# Полный цикл: замена, ONNX, история
# ---------------------------------------------------------------------------


def test_run_retrain_replaces_when_improved(tmp_path: Path) -> None:
    cfg = _small_config(tmp_path)
    settings = RetrainConfig(
        days=1,
        model_path=tmp_path / "models" / "model.pt",
        history_dir=tmp_path / "models" / "history",
    )
    progress_calls: list[tuple[str, float]] = []

    def progress(stage: str, fraction: float, message: str, extra: dict) -> None:
        progress_calls.append((stage, fraction))

    report = run_retrain(
        cfg, _frame(days=1), settings=settings, progress=progress
    )

    assert report["replaced"] is True
    assert settings.model_path.exists()
    assert report["onnx_exported"] is True
    assert (tmp_path / "models" / "model.onnx").exists()
    assert (tmp_path / "models" / "model_onnx.json").exists()
    assert report["history"] and Path(report["history"]["checkpoint"]).exists()
    assert report["loss_history"], "потери по эпохам должны возвращаться"
    assert any(stage == "done" for stage, _ in progress_calls)

    meta = json.loads(Path(report["history"]["meta"]).read_text(encoding="utf-8"))
    assert meta["f1_new"] >= meta["f1_old"]
    assert meta["improved"] is True

    history = load_history(tmp_path / "models" / "history")
    assert len(history) == 1
    assert "f1_old" in history[0]


def test_run_retrain_keeps_model_without_improvement(tmp_path: Path) -> None:
    cfg = _small_config(tmp_path)
    settings = RetrainConfig(
        days=1,
        model_path=tmp_path / "models" / "model.pt",
        history_dir=tmp_path / "models" / "history",
    )
    df = _frame(days=1)

    first = run_retrain(cfg, df, settings=settings)
    assert first["replaced"] is True
    before = settings.model_path.read_bytes()

    # Повторный запуск на тех же данных: модель уже обучена на этом же
    # распределении, поэтому улучшение не достигает порога 1 %.
    second = run_retrain(cfg, df, settings=settings)
    assert second["replaced"] is False
    assert second["improved"] is False
    assert settings.model_path.read_bytes() == before
    assert second["history"] is None


def test_run_retrain_rejects_small_holdout(tmp_path: Path) -> None:
    cfg = _small_config(tmp_path)
    settings = RetrainConfig(
        days=1,
        holdout_frac=0.01,
        model_path=tmp_path / "models" / "model.pt",
    )
    with pytest.raises(ValueError, match="контрольной выборки"):
        run_retrain(cfg, _frame(days=1), settings=settings)
