"""F-DSK-01/07 (покрытие): ветки инициализации бэкенда десктоп-приложения.

Проверяются graceful-режимы init_backend: отсутствие onnxruntime, ошибка
загрузки ONNX-модели, отсутствие модели, невалидный CSV, отсутствие данных,
профиль в режиме «Полный», а также запуск внутреннего Flask-сервера.
"""
from __future__ import annotations

import socket
import types


import desktop_window as dw
from desktop_window import backend


def _args(tmp_path, data=None):
    return types.SimpleNamespace(model=None, meta=None, data=data)


def _prepare(monkeypatch, tmp_path, mode="light"):
    monkeypatch.setenv("TZ_SETTINGS_PATH", str(tmp_path / "settings.json"))
    monkeypatch.setattr(backend, "setup_logging", lambda: None)
    monkeypatch.setattr(backend, "MODEL", {})
    monkeypatch.setattr(backend, "STATE", dict(backend.STATE))
    lines: list[str] = []
    monkeypatch.setattr(backend, "log", lambda message: lines.append(str(message)))
    return lines


def test_init_backend_import_error_is_graceful(monkeypatch, tmp_path) -> None:
    lines = _prepare(monkeypatch, tmp_path)
    model = tmp_path / "model.onnx"
    meta = tmp_path / "model_onnx.json"
    model.write_bytes(b"")
    meta.write_text("{}", encoding="utf-8")

    def raise_import(*args, **kwargs):
        raise ImportError("onnxruntime не установлен")

    monkeypatch.setattr(backend, "resolve_model_args", lambda m, meta_arg: (model, meta))
    monkeypatch.setattr(backend, "load_onnx_model", raise_import)
    dw.init_backend(_args(tmp_path))
    assert any("onnxruntime" in line for line in lines)


def test_init_backend_model_load_error_is_graceful(monkeypatch, tmp_path) -> None:
    lines = _prepare(monkeypatch, tmp_path)
    model = tmp_path / "model.onnx"
    meta = tmp_path / "model_onnx.json"
    model.write_bytes(b"")
    meta.write_text("{}", encoding="utf-8")

    def raise_error(*args, **kwargs):
        raise RuntimeError("битая модель")

    monkeypatch.setattr(backend, "resolve_model_args", lambda m, meta_arg: (model, meta))
    monkeypatch.setattr(backend, "load_onnx_model", raise_error)
    dw.init_backend(_args(tmp_path))
    assert any("не удалось загрузить ONNX-модель" in line for line in lines)


def test_init_backend_missing_model_logs_warning(monkeypatch, tmp_path) -> None:
    lines = _prepare(monkeypatch, tmp_path)
    missing = tmp_path / "missing.onnx"
    monkeypatch.setattr(backend, "resolve_model_args", lambda m, meta: (missing, missing))
    dw.init_backend(_args(tmp_path))
    assert any("ONNX-модель не найдена" in line for line in lines)


def test_init_backend_invalid_csv_logs_data_error(monkeypatch, tmp_path) -> None:
    lines = _prepare(monkeypatch, tmp_path)
    bad = tmp_path / "bad.csv"
    bad.write_text("not,a,telemetry\n1,2,3\n", encoding="utf-8")
    dw.init_backend(_args(tmp_path, data=str(bad)))
    assert any("Данные не загружены" in line for line in lines)


def test_init_backend_without_data_logs_hint(monkeypatch, tmp_path) -> None:
    lines = _prepare(monkeypatch, tmp_path)
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setattr(backend, "DATA_DIR", empty)
    monkeypatch.setattr(dw, "BASE_DIR", empty)
    monkeypatch.setattr(backend, "resolve_model_args", lambda m, meta: (empty / "m", empty / "j"))
    dw.init_backend(_args(tmp_path))
    assert any("откройте CSV" in line for line in lines)


def test_init_backend_full_mode_from_profile(monkeypatch, tmp_path) -> None:
    _prepare(monkeypatch, tmp_path)
    monkeypatch.setattr(dw, "load_settings", lambda: {"mode": "full"})
    monkeypatch.setattr(backend, "full_mode_available", lambda: True)
    monkeypatch.setattr(backend, "APP_MODE", "light")
    monkeypatch.setattr(backend, "resolve_model_args", lambda m, meta: (tmp_path / "m", tmp_path / "j"))
    dw.init_backend(_args(tmp_path))
    assert backend.APP_MODE == "full"


def test_start_server_waits_for_port(monkeypatch, tmp_path) -> None:
    _prepare(monkeypatch, tmp_path)
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    port = listener.getsockname()[1]
    try:
        monkeypatch.setattr(backend, "_free_port", lambda requested: port)
        monkeypatch.setattr(backend, "app", types.SimpleNamespace(run=lambda **kwargs: None))
        url = dw.start_server("127.0.0.1", port)
        assert url == f"http://127.0.0.1:{port}"
    finally:
        listener.close()
