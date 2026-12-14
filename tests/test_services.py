"""Тесты реестра сервис-специфичных моделей (F-MSV-01)."""
from __future__ import annotations

import pytest

from src.services import (
    DEFAULT_SERVICE,
    ServicePaths,
    ensure_service_dir,
    has_service_model,
    list_services,
    normalize_service,
    service_paths,
)


# ---------- нормализация имён ----------


def test_normalize_empty_is_default() -> None:
    assert normalize_service(None) == DEFAULT_SERVICE
    assert normalize_service("") == DEFAULT_SERVICE
    assert normalize_service("   ") == DEFAULT_SERVICE
    assert normalize_service("default") == "default"


def test_normalize_strips_and_keeps_case() -> None:
    assert normalize_service("  checkout ") == "checkout"
    assert normalize_service("Orders-Service") == "Orders-Service"
    assert normalize_service("svc_1.prod") == "svc_1.prod"


@pytest.mark.parametrize(
    "bad",
    ["../etc", "a/b", "a\\b", "..", ".hidden", "-lead", "x" * 65, "history", "HISTORY", "сервис"],
)
def test_normalize_rejects_unsafe(bad: str) -> None:
    with pytest.raises(ValueError):
        normalize_service(bad)


# ---------- пути ----------


def test_service_paths_layout(tmp_path) -> None:
    paths = service_paths(tmp_path, "checkout")
    assert isinstance(paths, ServicePaths)
    assert paths.dir == tmp_path / "checkout"
    assert paths.checkpoint == tmp_path / "checkout" / "model.pt"
    assert paths.checkpoint_meta == tmp_path / "checkout" / "model_meta.json"
    assert paths.onnx == tmp_path / "checkout" / "model.onnx"
    assert paths.onnx_meta == tmp_path / "checkout" / "model_onnx.json"
    assert not paths.exists()
    assert paths.as_dict()["service"] == "checkout"


def test_service_paths_default(tmp_path) -> None:
    paths = service_paths(tmp_path, None)
    assert paths.service == "default"
    assert paths.dir == tmp_path / "default"


def test_service_paths_reject_traversal(tmp_path) -> None:
    with pytest.raises(ValueError):
        service_paths(tmp_path, "../outside")


def test_ensure_service_dir_creates(tmp_path) -> None:
    paths = ensure_service_dir(tmp_path, "payments")
    assert paths.dir.is_dir()
    assert not paths.exists()  # каталог есть, моделей нет


# ---------- наличие и перечисление ----------


def test_has_service_model(tmp_path) -> None:
    assert not has_service_model(tmp_path, "checkout")
    paths = ensure_service_dir(tmp_path, "checkout")
    paths.onnx.write_bytes(b"onnx")
    assert has_service_model(tmp_path, "checkout")
    assert service_paths(tmp_path, "checkout").has_onnx
    assert not service_paths(tmp_path, "checkout").has_checkpoint


def test_has_service_model_checkpoint_only(tmp_path) -> None:
    paths = ensure_service_dir(tmp_path, "legacy-svc")
    paths.checkpoint.write_bytes(b"pt")
    assert has_service_model(tmp_path, "legacy-svc")


def test_list_services_empty(tmp_path) -> None:
    assert list_services(tmp_path) == []
    assert list_services(tmp_path / "missing") == []


def test_list_services_order_and_filtering(tmp_path) -> None:
    for name in ("payments", "checkout", "default"):
        ensure_service_dir(tmp_path, name).onnx.write_bytes(b"m")
    # каталог без модели — не сервис
    ensure_service_dir(tmp_path, "empty-dir")
    # history — зарезервирован (F-RET-05)
    history = tmp_path / "history"
    history.mkdir()
    (history / "model_2026.pt").write_bytes(b"h")
    # скрытый каталог и обычный файл игнорируются
    (tmp_path / ".git").mkdir()
    (tmp_path / "model.onnx").write_bytes(b"legacy")

    services = list_services(tmp_path)
    assert [item["service"] for item in services] == ["default", "checkout", "payments"]
    assert all(item["has_onnx"] for item in services)
    assert services[0]["dir"] == str(tmp_path / "default")


def test_list_services_invalid_dirnames_skipped(tmp_path) -> None:
    # каталог с недопустимым именем не должен ронять перечисление
    (tmp_path / "bad name").mkdir()
    (tmp_path / "bad name" / "model.onnx").write_bytes(b"m")
    ensure_service_dir(tmp_path, "good").onnx.write_bytes(b"m")
    assert [item["service"] for item in list_services(tmp_path)] == ["good"]
