"""NF-08: автономный десктоп-бандл (PyInstaller, «Лёгкий» режим, ≤ 300 МБ).

Статические проверки spec/скриптов + юнит-тесты writable-каталога и
посева bundled-модели (frozen-режим симулируется monkeypatch).
Если бандл реально собран (reports/bundle_size.json) — проверяется отчёт.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import desktop_app

ROOT = Path(__file__).resolve().parent.parent


# ---------- spec и скрипты сборки ----------


def test_spec_exists_and_excludes_torch() -> None:
    spec = (ROOT / "desktop.spec").read_text(encoding="utf-8")
    assert '"desktop_window.py"' in spec
    for mod in ("torch", "torchvision", "torchaudio", "sympy", "matplotlib", "sklearn"):
        assert f'"{mod}"' in spec
    assert "console=False" in spec  # оконное приложение
    assert 'name="AnomalyDetector"' in spec


def test_spec_bundles_resources() -> None:
    spec = (ROOT / "desktop.spec").read_text(encoding="utf-8")
    for resource in ("web/templates", "assets", "docs", "models/default"):
        assert resource in spec
    assert "model.onnx" in spec and "model_onnx.json" in spec
    assert "onnxruntime.capi._pybind_state" in spec


def test_build_scripts_exist() -> None:
    assert (ROOT / "build_desktop.py").exists()
    assert (ROOT / "build_desktop.bat").exists()
    assert (ROOT / "scripts" / "make_appimage.sh").exists()
    build = (ROOT / "build_desktop.py").read_text(encoding="utf-8")
    assert "SIZE_LIMIT_MB = 300.0" in build
    assert "bundle_size.json" in build
    assert "--smoke" in build


# ---------- writable-каталог (frozen-режим) ----------


def test_data_dir_equals_base_in_source() -> None:
    assert desktop_app.DATA_DIR == desktop_app.BASE_DIR
    assert desktop_app.writable_dir() == desktop_app.BASE_DIR


def test_writable_dir_frozen_portable(monkeypatch, tmp_path) -> None:
    exe_dir = tmp_path / "AnomalyDetector"
    exe_dir.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "AnomalyDetector"))
    assert desktop_app.writable_dir() == exe_dir
    assert not (exe_dir / ".write_test").exists()  # проба убрана


def test_writable_dir_frozen_readonly_windows(monkeypatch, tmp_path) -> None:
    exe_dir = tmp_path / "Program Files" / "AnomalyDetector"
    exe_dir.mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "AnomalyDetector.exe"))
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "Local"))
    monkeypatch.setattr(Path, "write_text", lambda *a, **k: (_ for _ in ()).throw(OSError("read-only")))
    assert desktop_app.writable_dir() == tmp_path / "Local" / "AnomalyDetector"


def test_writable_dir_frozen_readonly_linux(monkeypatch, tmp_path) -> None:
    exe_dir = tmp_path / "squashfs-root"
    exe_dir.mkdir()
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe_dir / "AnomalyDetector"))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(Path, "write_text", lambda *a, **k: (_ for _ in ()).throw(OSError("read-only")))
    assert desktop_app.writable_dir() == tmp_path / "home" / ".anomaly_detector"


# ---------- посев bundled-модели ----------


@pytest.fixture()
def frozen_dirs(monkeypatch, tmp_path):
    resources = tmp_path / "resources"
    writable = tmp_path / "writable"
    (resources / "models" / "default").mkdir(parents=True)
    for name in ("model.onnx", "model_onnx.json", "model_meta.json"):
        (resources / "models" / "default" / name).write_text(name, encoding="utf-8")
    monkeypatch.setattr(desktop_app, "BASE_DIR", resources)
    monkeypatch.setattr(desktop_app, "DATA_DIR", writable)
    monkeypatch.setattr(desktop_app, "MODELS_DIR", writable / "models")
    return resources, writable


def test_seed_bundled_models_copies(frozen_dirs) -> None:
    _, writable = frozen_dirs
    desktop_app.seed_bundled_models()
    dst = writable / "models" / "default"
    assert (dst / "model.onnx").read_text(encoding="utf-8") == "model.onnx"
    assert (dst / "model_onnx.json").exists()
    assert (dst / "model_meta.json").exists()


def test_seed_bundled_models_keeps_existing(frozen_dirs) -> None:
    _, writable = frozen_dirs
    dst = writable / "models" / "default"
    dst.mkdir(parents=True)
    (dst / "model.onnx").write_text("переобученная", encoding="utf-8")
    desktop_app.seed_bundled_models()
    assert (dst / "model.onnx").read_text(encoding="utf-8") == "переобученная"


def test_seed_noop_in_source(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(desktop_app, "DATA_DIR", tmp_path)
    monkeypatch.setattr(desktop_app, "BASE_DIR", tmp_path)
    desktop_app.seed_bundled_models()
    assert not (tmp_path / "models").exists()


def test_seed_missing_bundle_dir_graceful(frozen_dirs) -> None:
    resources, writable = frozen_dirs
    (resources / "models" / "default" / "model.onnx").unlink()
    (resources / "models" / "default" / "model_onnx.json").unlink()
    (resources / "models" / "default" / "model_meta.json").unlink()
    (resources / "models" / "default").rmdir()
    desktop_app.seed_bundled_models()  # нет каталога в бандле — не падаем
    assert not (writable / "models").exists()


# ---------- отчёт о реальной сборке (если бандл собран) ----------


def test_bundle_size_report_if_present() -> None:
    report_path = ROOT / "reports" / "bundle_size.json"
    if not report_path.exists():
        pytest.skip("бандл не собран в этом окружении (python build_desktop.py)")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["size_ok"] is True
    assert report["size_mb"] <= 300.0
    assert report["torch_included"] is False
    if "smoke" in report:
        assert report["smoke"]["ok"] is True
        assert report["smoke"]["health"]["mode"] == "light"


def test_appimage_size_report_if_present() -> None:
    report_path = ROOT / "reports" / "appimage_size.json"
    if not report_path.exists():
        pytest.skip("AppImage не собран (bash scripts/make_appimage.sh)")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["size_ok"] is True
    assert report["size_mb"] <= 300.0
