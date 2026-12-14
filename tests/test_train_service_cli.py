"""F-MSV-05: CLI обучения с флагом --service (train.py + export_onnx.py).

Сервис-специфичная модель сохраняется в models/{service}/, данные
фильтруются по столбцу service, имя валидируется, явный --out уважается.
"""
from __future__ import annotations

import json
import sys

import pytest

import desktop_app
import export_onnx as export_cli
import train as train_cli
from config import Config
from src.generator import generate_telemetry
from src.train import train as real_train


def _cfg(tmp) -> Config:
    cfg = Config()
    cfg.window = 10
    cfg.epochs = 2
    cfg.model_dir = tmp / "models"
    cfg.report_dir = tmp / "reports"
    cfg.data_dir = tmp / "data"
    cfg.ensure_dirs()
    return cfg


@pytest.fixture()
def env(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    monkeypatch.setattr(train_cli, "Config", lambda: cfg)
    df = generate_telemetry(days=1, start="2026-03-01", service="checkout", seed=11)
    csv = tmp_path / "data" / "checkout.csv"
    df.to_csv(csv, index=False)
    return train_cli, cfg, tmp_path, csv


def _run(monkeypatch, *argv: str) -> None:
    monkeypatch.setattr(sys, "argv", ["train.py", *argv])
    train_cli.main()


# ---------- train.py ----------


def test_train_service_saves_to_service_dir(env, monkeypatch) -> None:
    _, cfg, tmp, csv = env
    _run(monkeypatch, "--data", str(csv), "--service", "checkout")
    service_dir = tmp / "models" / "checkout"
    assert (service_dir / "model.pt").exists()
    assert (service_dir / "model_meta.json").exists()
    info = json.loads((service_dir / "train_info.json").read_text(encoding="utf-8"))
    assert info["service"] == "checkout"
    # корневая раскладка не тронута
    assert not (tmp / "models" / "model.pt").exists()


def test_train_filters_rows_by_service(env, monkeypatch, tmp_path) -> None:
    _, cfg, tmp, csv = env
    payments = generate_telemetry(days=1, start="2026-03-01", service="payments", seed=12)
    mixed = tmp / "data" / "mixed.csv"
    import pandas as pd

    pd.concat(
        [pd.read_csv(csv), payments.head(300)], ignore_index=True
    ).to_csv(mixed, index=False)

    captured = []

    def spy(cfg, df, **kwargs):
        captured.append(df)
        return real_train(cfg, df, **kwargs)

    monkeypatch.setattr(train_cli, "train", spy)
    _run(monkeypatch, "--data", str(mixed), "--service", "checkout")
    assert len(captured) == 1
    assert set(captured[0]["service"]) == {"checkout"}
    assert len(captured[0]) == 1440


def test_train_default_service(env, monkeypatch, tmp_path) -> None:
    _, cfg, tmp, _ = env
    csv = tmp / "data" / "default.csv"
    generate_telemetry(days=1, start="2026-03-01", service="default", seed=11).to_csv(
        csv, index=False
    )
    _run(monkeypatch, "--data", str(csv), "--service", "default")
    assert (tmp / "models" / "default" / "model.pt").exists()


def test_train_invalid_service_name(env, monkeypatch) -> None:
    _, _, _, csv = env
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, "--data", str(csv), "--service", "../etc")
    assert exc.value.code == 2


def test_train_service_no_rows(env, monkeypatch, tmp_path) -> None:
    _, _, tmp, _ = env
    other = tmp / "data" / "payments.csv"
    generate_telemetry(days=1, start="2026-03-01", service="payments", seed=12).to_csv(
        other, index=False
    )
    with pytest.raises(SystemExit) as exc:
        _run(monkeypatch, "--data", str(other), "--service", "checkout")
    assert exc.value.code == 2


def test_train_explicit_out_overrides(env, monkeypatch, tmp_path) -> None:
    _, _, tmp, csv = env
    out = tmp / "custom" / "model.pt"
    _run(monkeypatch, "--data", str(csv), "--service", "checkout", "--out", str(out))
    assert out.exists()
    info = json.loads((out.parent / "train_info.json").read_text(encoding="utf-8"))
    assert info["service"] == "checkout"
    assert not (tmp / "models" / "checkout" / "model.pt").exists()


def test_train_without_service_keeps_layout(env, monkeypatch) -> None:
    _, _, tmp, csv = env
    _run(monkeypatch, "--data", str(csv))
    assert (tmp / "models" / "model.pt").exists()
    assert not (tmp / "models" / "checkout").exists()


def test_load_telemetry_keeps_multiservice_rows(tmp_path) -> None:
    """Регрессия: дедупликация по (timestamp, service), а не только timestamp."""
    import pandas as pd

    from src.data import load_telemetry

    checkout = generate_telemetry(days=1, start="2026-03-01", service="checkout", seed=11)
    payments = generate_telemetry(days=1, start="2026-03-01", service="payments", seed=12)
    csv = tmp_path / "multi.csv"
    pd.concat([checkout, payments.head(300)], ignore_index=True).to_csv(csv, index=False)
    df = load_telemetry(csv)
    assert len(df) == 1740
    assert set(df["service"]) == {"checkout", "payments"}


# ---------- export_onnx.py ----------


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("export_service")
    cfg = _cfg(tmp)
    df = generate_telemetry(days=1, start="2026-03-01", service="checkout", seed=11)
    service_dir = tmp / "models" / "checkout"
    service_dir.mkdir(parents=True)
    real_train(cfg, df, model_path=service_dir / "model.pt", verbose=False)
    return tmp


def test_export_service_cli(trained, monkeypatch) -> None:
    monkeypatch.setattr(export_cli, "BASE_DIR", trained)
    monkeypatch.setattr(
        sys, "argv", ["export_onnx.py", "--service", "checkout", "--no-verify"]
    )
    export_cli.main()
    onnx = trained / "models" / "checkout" / "model.onnx"
    meta_path = trained / "models" / "checkout" / "model_onnx.json"
    assert onnx.exists() and meta_path.exists()
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["service"] == "checkout"
    model = desktop_app.load_onnx_model(onnx, meta_path)
    assert int(model["window"]) == 10


def test_export_service_explicit_paths(trained, monkeypatch) -> None:
    monkeypatch.setattr(export_cli, "BASE_DIR", trained)
    out, meta = trained / "x.onnx", trained / "x.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "export_onnx.py", "--service", "checkout", "--no-verify",
            "--out", str(out), "--meta", str(meta),
        ],
    )
    export_cli.main()
    assert out.exists() and meta.exists()
    assert json.loads(meta.read_text(encoding="utf-8"))["service"] == "checkout"


def test_export_invalid_service(trained, monkeypatch) -> None:
    monkeypatch.setattr(export_cli, "BASE_DIR", trained)
    monkeypatch.setattr(sys, "argv", ["export_onnx.py", "--service", "a/b"])
    with pytest.raises(SystemExit) as exc:
        export_cli.main()
    assert exc.value.code == 2
