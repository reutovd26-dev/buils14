# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller-сборка десктоп-приложения (NF-08).

Автономный бандл «Лёгкого» режима (ONNX only, без PyTorch):
обнаружение, объяснения, алертинг, дрейф, отчёты — весь функционал
дашборда в нативном окне pywebview (fallback на браузер, F-DSK-08).

Сборка:  python build_desktop.py          (Linux/macOS/Windows)
         build_desktop.bat               (Windows)

Размер контролируется build_desktop.py: лимит ТЗ — 300 МБ.
"""
import sys
from pathlib import Path

ROOT = Path(SPECPATH)

# Ресурсы: шаблон дашборда, иконки, руководства, fallback-модель (F-MSV-02)
# и пример телеметрии для первого запуска.
datas = [
    (str(ROOT / "web" / "templates"), "web/templates"),
    (str(ROOT / "assets"), "assets"),
    (str(ROOT / "docs"), "docs"),
    (str(ROOT / "models" / "default" / "model.onnx"), "models/default"),
    (str(ROOT / "models" / "default" / "model_onnx.json"), "models/default"),
    (str(ROOT / "models" / "default" / "model_meta.json"), "models/default"),
]
if (ROOT / "data" / "telemetry.csv").exists():
    datas.append((str(ROOT / "data" / "telemetry.csv"), "data"))

# «Лёгкий» режим: PyTorch и всё обучение/экспорт/графики отчётов не нужны —
# инференс идёт через ONNX Runtime, графики рисует JS в дашборде.
excludes = [
    "torch", "torchvision", "torchaudio", "torchgen", "functorch",
    "sympy", "networkx", "filelock", "fsspec",
    "onnx", "google.protobuf",          # экспорт ONNX — только «Полный» режим
    "matplotlib", "sklearn", "scipy",   # evaluate/experiments — не в бандле
    "pytest", "IPython", "tkinter",
    "pandas.tests", "numpy.tests", "numpy.f2py",
]

hiddenimports = [
    "onnxruntime.capi._pybind_state",
    "desktop_app",
    "config",
]
if sys.platform.startswith("win"):
    hiddenimports += [
        "webview.platforms.edgechromium",
        "webview.platforms.winforms",
        "pystray._win32",
    ]
elif sys.platform == "darwin":
    hiddenimports += ["pystray._darwin"]
else:
    hiddenimports += ["pystray._xorg", "webview.platforms.gtk"]

a = Analysis(
    ["desktop_window.py"],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="AnomalyDetector",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # оконное приложение: журнал в профиле (setup_logging)
    icon=str(ROOT / "assets" / "app.ico") if sys.platform.startswith("win") else None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="AnomalyDetector",
)
