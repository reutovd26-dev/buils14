#!/usr/bin/env python3
"""Сборка автономного десктоп-бандла (NF-08): PyInstaller, «Лёгкий» режим.

    python build_desktop.py             # сборка + контроль размера ≤ 300 МБ
    python build_desktop.py --smoke     # + смоук-тест бандла (HTTP health)
    python build_desktop.py --skip-build  # только замер/смоук готового бандла

Результат: dist/AnomalyDetector/ (onedir; Windows — .exe, Linux — ELF,
пригодно для упаковки в AppImage через scripts/make_appimage.sh).
Отчёт о размере: reports/bundle_size.json. PyTorch в бандл не входит
(excludes в desktop.spec) — инференс через ONNX Runtime.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DIST = ROOT / "dist" / "AnomalyDetector"
SIZE_LIMIT_MB = 300.0


def ensure_pyinstaller() -> None:
    try:
        import PyInstaller  # noqa: F401
        return
    except ImportError:
        pass
    print("PyInstaller не найден — устанавливаю…")
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "--quiet", "pyinstaller>=6,<7"]
    )


def build() -> None:
    ensure_pyinstaller()
    subprocess.check_call(
        [
            sys.executable, "-m", "PyInstaller",
            "--noconfirm", "--clean",
            "--distpath", str(ROOT / "dist"),
            "--workpath", str(ROOT / "build" / "pyinstaller"),
            str(ROOT / "desktop.spec"),
        ],
        cwd=ROOT,
    )


def dir_size_mb(path: Path) -> float:
    total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return round(total / (1024 * 1024), 1)


def exe_path() -> Path:
    name = "AnomalyDetector.exe" if sys.platform.startswith("win") else "AnomalyDetector"
    return DIST / name


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def smoke_test() -> dict:
    """Запускает бандл в браузерном режиме и проверяет HTTP API."""
    port = free_port()
    env = dict(os.environ)
    env["TZ_DESKTOP_MODE"] = "light"
    proc = subprocess.Popen(
        [str(exe_path()), "--browser", "--no-browser", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=env,
    )
    base = f"http://127.0.0.1:{port}"
    result: dict = {"ok": False, "url": base}
    try:
        deadline = time.monotonic() + 90
        health = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"бандл завершился с кодом {proc.returncode}")
            try:
                with urllib.request.urlopen(base + "/api/health", timeout=2) as resp:
                    health = json.loads(resp.read().decode("utf-8"))
                break
            except OSError:
                time.sleep(0.5)
        if health is None:
            raise RuntimeError("health не ответил за 90 с")
        result["health"] = health
        with urllib.request.urlopen(base + "/", timeout=10) as resp:
            html = resp.read().decode("utf-8")
        result["index_ok"] = resp.status == 200 and "Дашборд" in html or "аномал" in html.lower()
        result["ok"] = bool(
            health.get("status") == "ok"
            and health.get("mode") == "light"
            and health.get("full_cycle") is False
            and result["index_ok"]
        )
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="смоук-тест после сборки")
    parser.add_argument("--skip-build", action="store_true", help="не собирать, только замер")
    args = parser.parse_args()

    if not args.skip_build:
        build()
    if not exe_path().exists():
        raise SystemExit(f"Бандл не найден: {exe_path()}")

    size_mb = dir_size_mb(DIST)
    torch_files = [
        str(p.relative_to(DIST))
        for p in DIST.rglob("*")
        if p.is_file() and ("torch" in p.name.lower() or p.name.lower().startswith("libtorch"))
    ]
    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "platform": sys.platform,
        "python": sys.version.split()[0],
        "bundle": str(DIST),
        "size_mb": size_mb,
        "limit_mb": SIZE_LIMIT_MB,
        "size_ok": size_mb <= SIZE_LIMIT_MB,
        "torch_included": bool(torch_files),
        "torch_files": torch_files[:10],
    }
    if args.smoke:
        report["smoke"] = smoke_test()

    reports_dir = ROOT / "reports"
    reports_dir.mkdir(exist_ok=True)
    (reports_dir / "bundle_size.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Размер бандла: {size_mb} МБ (лимит {SIZE_LIMIT_MB} МБ) — "
          f"{'OK' if report['size_ok'] else 'ПРЕВЫШЕН'}")
    print(f"PyTorch в бандле: {'ДА (ошибка)' if torch_files else 'нет'}")
    if args.smoke:
        print(f"Смоук-тест: {'OK' if report['smoke'].get('ok') else 'ПРОВАЛ'}")
        if not report["smoke"].get("ok"):
            print(json.dumps(report["smoke"], ensure_ascii=False, indent=2))
    ok = report["size_ok"] and not torch_files and (
        not args.smoke or report["smoke"].get("ok")
    )
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
