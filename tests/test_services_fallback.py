"""Тесты fallback-модели models/default/ (F-MSV-02).

resolve_model: своя модель сервиса → default → старая раскладка в корне.
ensure_default_model: идемпотентная миграция и обновление fallback после
переобучения. Интеграция: дефолтные пути desktop_app и миграция в web.app.
"""
from __future__ import annotations

import os

import pytest

from src.services import (
    DEFAULT_SERVICE,
    ResolvedModel,
    ensure_default_model,
    resolve_model,
    service_paths,
)


def _touch(path, content: str = "x") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _make_service(root, name: str, onnx: bool = True, checkpoint: bool = True) -> None:
    paths = service_paths(root, name)
    if onnx:
        _touch(paths.onnx, f"onnx-{name}")
        _touch(paths.onnx_meta, "{}")
    if checkpoint:
        _touch(paths.checkpoint, f"pt-{name}")
        _touch(paths.checkpoint_meta, "{}")


def _make_legacy(root, onnx: bool = True, checkpoint: bool = True) -> None:
    if onnx:
        _touch(root / "model.onnx", "onnx-legacy")
        _touch(root / "model_onnx.json", "{}")
    if checkpoint:
        _touch(root / "model.pt", "pt-legacy")
        _touch(root / "model_meta.json", "{}")


# ---------- resolve_model: своя модель ----------


def test_resolve_specific_onnx(tmp_path) -> None:
    _make_service(tmp_path, "checkout")
    _make_service(tmp_path, "default")
    resolved = resolve_model(tmp_path, "checkout", kind="onnx")
    assert isinstance(resolved, ResolvedModel)
    assert resolved.requested == "checkout"
    assert resolved.service == "checkout"
    assert resolved.fallback is False
    assert resolved.legacy is False
    assert resolved.path == tmp_path / "checkout" / "model.onnx"
    assert resolved.meta_path == tmp_path / "checkout" / "model_onnx.json"


def test_resolve_specific_checkpoint(tmp_path) -> None:
    _make_service(tmp_path, "payments", onnx=False)
    resolved = resolve_model(tmp_path, "payments", kind="checkpoint")
    assert resolved.service == "payments"
    assert resolved.fallback is False
    assert resolved.path == tmp_path / "payments" / "model.pt"
    assert resolved.meta_path == tmp_path / "payments" / "model_meta.json"


def test_resolve_default_directly(tmp_path) -> None:
    _make_service(tmp_path, "default")
    resolved = resolve_model(tmp_path, None)
    assert resolved.requested == DEFAULT_SERVICE
    assert resolved.service == DEFAULT_SERVICE
    assert resolved.fallback is False


# ---------- resolve_model: fallback на default ----------


def test_resolve_missing_service_falls_back(tmp_path) -> None:
    _make_service(tmp_path, "default")
    resolved = resolve_model(tmp_path, "checkout")
    assert resolved.requested == "checkout"
    assert resolved.service == DEFAULT_SERVICE
    assert resolved.fallback is True
    assert resolved.path == tmp_path / "default" / "model.onnx"


def test_resolve_empty_service_dir_falls_back(tmp_path) -> None:
    (tmp_path / "checkout").mkdir()
    _make_service(tmp_path, "default")
    assert resolve_model(tmp_path, "checkout").fallback is True


def test_resolve_kind_mismatch_falls_back(tmp_path) -> None:
    # у checkout есть только чекпоинт, запрошен ONNX → default ONNX
    _make_service(tmp_path, "checkout", onnx=False)
    _make_service(tmp_path, "default")
    resolved = resolve_model(tmp_path, "checkout", kind="onnx")
    assert resolved.fallback is True
    assert resolved.path == tmp_path / "default" / "model.onnx"
    # а вот чекпоинт берётся свой
    assert resolve_model(tmp_path, "checkout", kind="checkpoint").fallback is False


def test_resolve_nothing_returns_none(tmp_path) -> None:
    assert resolve_model(tmp_path, "checkout") is None
    assert resolve_model(tmp_path, None, kind="checkpoint") is None


# ---------- resolve_model: старая раскладка ----------


def test_resolve_legacy_root(tmp_path) -> None:
    _make_legacy(tmp_path)
    resolved = resolve_model(tmp_path, None)
    assert resolved.legacy is True
    assert resolved.service == DEFAULT_SERVICE
    assert resolved.fallback is False
    assert resolved.path == tmp_path / "model.onnx"


def test_resolve_legacy_root_for_unknown_service(tmp_path) -> None:
    _make_legacy(tmp_path)
    resolved = resolve_model(tmp_path, "checkout")
    assert resolved.legacy is True
    assert resolved.fallback is True
    assert resolved.path == tmp_path / "model.onnx"


def test_default_dir_preferred_over_legacy(tmp_path) -> None:
    _make_legacy(tmp_path)
    _make_service(tmp_path, "default")
    resolved = resolve_model(tmp_path, None)
    assert resolved.legacy is False
    assert resolved.path == tmp_path / "default" / "model.onnx"


def test_legacy_checkpoint_kind(tmp_path) -> None:
    _make_legacy(tmp_path, onnx=False)
    assert resolve_model(tmp_path, None, kind="onnx") is None
    resolved = resolve_model(tmp_path, None, kind="checkpoint")
    assert resolved.legacy is True
    assert resolved.path == tmp_path / "model.pt"


# ---------- resolve_model: валидация ----------


def test_resolve_bad_kind(tmp_path) -> None:
    with pytest.raises(ValueError):
        resolve_model(tmp_path, None, kind="torchscript")


@pytest.mark.parametrize("bad", ["../etc", "a/b", "history", ".hidden"])
def test_resolve_unsafe_service(tmp_path, bad: str) -> None:
    with pytest.raises(ValueError):
        resolve_model(tmp_path, bad)


def test_resolve_as_dict(tmp_path) -> None:
    _make_service(tmp_path, "default")
    data = resolve_model(tmp_path, "checkout").as_dict()
    assert data["requested"] == "checkout"
    assert data["service"] == "default"
    assert data["kind"] == "onnx"
    assert data["fallback"] is True
    assert data["legacy"] is False
    assert data["path"].endswith("model.onnx")
    assert data["meta_path"].endswith("model_onnx.json")


# ---------- ensure_default_model: миграция ----------


def test_ensure_copies_legacy_files(tmp_path) -> None:
    _make_legacy(tmp_path)
    paths = ensure_default_model(tmp_path)
    assert paths.dir == tmp_path / "default"
    assert paths.has_onnx and paths.has_checkpoint
    assert paths.onnx.read_text(encoding="utf-8") == "onnx-legacy"
    assert paths.checkpoint.read_text(encoding="utf-8") == "pt-legacy"
    assert paths.onnx_meta.exists() and paths.checkpoint_meta.exists()
    # исходники старой раскладки не удаляются (обратная совместимость)
    assert (tmp_path / "model.onnx").exists()


def test_ensure_idempotent(tmp_path) -> None:
    _make_legacy(tmp_path)
    ensure_default_model(tmp_path)
    target = tmp_path / "default" / "model.onnx"
    target.write_text("custom", encoding="utf-8")
    ensure_default_model(tmp_path)
    assert target.read_text(encoding="utf-8") == "custom"  # не перезаписан


def test_ensure_partial_legacy(tmp_path) -> None:
    _make_legacy(tmp_path, checkpoint=False)
    paths = ensure_default_model(tmp_path)
    assert paths.has_onnx
    assert not paths.has_checkpoint


def test_ensure_no_legacy_noop(tmp_path) -> None:
    paths = ensure_default_model(tmp_path)
    assert not paths.dir.exists()
    assert not paths.exists()


def test_ensure_missing_root_noop(tmp_path) -> None:
    paths = ensure_default_model(tmp_path / "nope")
    assert not paths.exists()


def test_ensure_keeps_existing_default(tmp_path) -> None:
    _make_legacy(tmp_path)
    _make_service(tmp_path, "default")
    ensure_default_model(tmp_path)
    assert (tmp_path / "default" / "model.onnx").read_text(encoding="utf-8") == "onnx-default"


# ---------- ensure_default_model: refresh после переобучения ----------


def test_refresh_updates_older_default(tmp_path) -> None:
    _make_legacy(tmp_path)
    ensure_default_model(tmp_path)
    legacy = tmp_path / "model.onnx"
    default = tmp_path / "default" / "model.onnx"
    legacy.write_text("retrained", encoding="utf-8")
    os.utime(legacy, (2_000_000_000, 2_000_000_000))
    os.utime(default, (1_000_000_000, 1_000_000_000))
    ensure_default_model(tmp_path, refresh=True)
    assert default.read_text(encoding="utf-8") == "retrained"


def test_refresh_keeps_newer_default(tmp_path) -> None:
    _make_legacy(tmp_path)
    ensure_default_model(tmp_path)
    legacy = tmp_path / "model.onnx"
    default = tmp_path / "default" / "model.onnx"
    default.write_text("newer-default", encoding="utf-8")
    os.utime(legacy, (1_000_000_000, 1_000_000_000))
    os.utime(default, (2_000_000_000, 2_000_000_000))
    ensure_default_model(tmp_path, refresh=True)
    assert default.read_text(encoding="utf-8") == "newer-default"


def test_no_refresh_keeps_older_default(tmp_path) -> None:
    _make_legacy(tmp_path)
    ensure_default_model(tmp_path)
    legacy = tmp_path / "model.onnx"
    default = tmp_path / "default" / "model.onnx"
    legacy.write_text("retrained", encoding="utf-8")
    os.utime(legacy, (2_000_000_000, 2_000_000_000))
    os.utime(default, (1_000_000_000, 1_000_000_000))
    ensure_default_model(tmp_path)  # refresh=False
    assert default.read_text(encoding="utf-8") == "onnx-legacy"


# ---------- интеграция: desktop_app и web.app ----------


def test_desktop_default_paths_use_default_dir() -> None:
    import desktop_app

    model_path, meta_path = desktop_app.default_model_paths()
    assert model_path.exists() and meta_path.exists()
    assert model_path.parent.name == DEFAULT_SERVICE
    assert model_path.name == "model.onnx"


def test_desktop_resolve_args_defaults() -> None:
    import desktop_app

    assert desktop_app.resolve_model_args(None, None) == desktop_app.default_model_paths()


def test_desktop_resolve_args_explicit_model_adjacent_meta(tmp_path) -> None:
    import desktop_app

    _make_service(tmp_path, "checkout")
    model, meta = desktop_app.resolve_model_args(str(tmp_path / "checkout" / "model.onnx"), None)
    assert model == tmp_path / "checkout" / "model.onnx"
    assert meta == tmp_path / "checkout" / "model_onnx.json"


def test_desktop_resolve_args_explicit_meta(tmp_path) -> None:
    import desktop_app

    custom = tmp_path / "custom.json"
    _touch(custom, "{}")
    model, meta = desktop_app.resolve_model_args(None, str(custom))
    assert meta == custom
    assert model.exists()


def test_web_migration_created_default_dir() -> None:
    from web import app as webapp

    assert webapp.MODELS_DIR.is_dir()
    assert (webapp.MODELS_DIR / "default").is_dir()
    assert webapp.MODEL_PATH.exists()
