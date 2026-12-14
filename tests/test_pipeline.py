"""Сквозной тест: генерация -> обучение -> обнаружение -> оценка."""
from __future__ import annotations

from pathlib import Path

from config import Config
from src.detect import load_model_bundle, run_detection, save_results
from src.evaluate import evaluate
from src.generator import generate_telemetry
from src.train import train


def test_full_pipeline(tmp_path: Path) -> None:
    df = generate_telemetry(days=2, start="2026-01-01", seed=5)
    data_path = tmp_path / "telemetry.csv"
    df.to_csv(data_path, index=False)

    cfg = Config()
    cfg.window = 10
    cfg.epochs = 2
    cfg.model_dir = tmp_path
    cfg.report_dir = tmp_path / "reports"
    cfg.ensure_dirs()

    train(cfg, df, model_path=tmp_path / "model.pt", verbose=False)
    assert (tmp_path / "model.pt").exists()
    assert (tmp_path / "train_info.json").exists()

    bundle = load_model_bundle(tmp_path / "model.pt")
    result, summary = run_detection(cfg, df, bundle)
    assert summary["threshold"] > 0
    assert summary["total_points"] == len(df)
    assert {"score", "is_anomaly_pred", "top_features"} <= set(result.columns)

    detections = tmp_path / "detections.csv"
    save_results(result, summary, detections, tmp_path / "summary.json")
    assert detections.exists()

    metrics = evaluate(detections, tmp_path / "reports", verbose=False)
    assert "adjusted" in metrics
    assert "events" in metrics
    assert (tmp_path / "reports" / "report.md").exists()
    assert (tmp_path / "reports" / "metrics.json").exists()
