"""Регрессия безопасности экспорта: CSV-инъекции и экранирование (TEST-005, D-28)."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import desktop_app
from src.data import FEATURES

PROJECT = Path(__file__).resolve().parent.parent


def _payload_csv() -> bytes:
    """CSV score-пути со всеми признаками и формульными пейлоадами."""
    n = 120
    rng = np.random.default_rng(5)
    df = pd.DataFrame({"timestamp": pd.date_range("2026-12-01", periods=n, freq="1min")})
    for name in FEATURES:
        df[name] = rng.uniform(10, 50, n)
    df["score"] = rng.uniform(0, 1, n)
    df["is_anomaly_pred"] = 0
    df.loc[10:15, "is_anomaly_pred"] = 1
    df["anomaly_type"] = ""
    df.loc[10:15, "anomaly_type"] = "=1+1"
    df["top_features"] = "@SUM(A1)"
    return df.to_csv(index=False).encode()


def _check_export(client) -> None:
    response = client.post(
        "/api/load",
        data={"file": (io.BytesIO(_payload_csv()), "inject.csv")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 200, response.get_json()
    response = client.get("/api/export")
    assert response.status_code == 200
    out = pd.read_csv(io.BytesIO(response.data))
    anomaly_cells = out["anomaly_type"].dropna().astype(str)
    feature_cells = out["top_features"].dropna().astype(str)
    assert len(anomaly_cells) and anomaly_cells.str.startswith("'=").all()
    assert len(feature_cells) and feature_cells.str.startswith("'@").all()
    # числовые колонки не изменены нейтрализацией
    assert out["score"].dtype.kind == "f"


def test_export_formula_neutralized_desktop() -> None:
    desktop_app.STATE.clear()
    _check_export(desktop_app.app.test_client())


def test_export_formula_neutralized_web() -> None:
    pytest.importorskip("torch")
    from web import app as webapp

    webapp.STATE.clear()
    _check_export(webapp.app.test_client())


def test_csv_safe_helper_prefixes() -> None:
    for prefix in ("=", "+", "-", "@"):
        assert desktop_app._csv_safe(prefix + "cmd") == "'" + prefix + "cmd"
    assert desktop_app._csv_safe("обычный текст") == "обычный текст"
    assert desktop_app._csv_safe(1.5) == 1.5
    assert desktop_app._csv_safe("") == ""
