"""Регрессия безопасности: обход каталога /reports/ (TEST-004, D-27)."""
from __future__ import annotations

from pathlib import Path

import pytest

import desktop_app

TRAVERSAL_PATHS = [
    "/reports/../config.py",
    "/reports/..%2Fconfig.py",
    "/reports/%2e%2e/config.py",
    "/reports/....//config.py",
]


@pytest.mark.parametrize("path", TRAVERSAL_PATHS)
def test_traversal_blocked_desktop(path) -> None:
    desktop_app.STATE.clear()
    client = desktop_app.app.test_client()
    assert client.get(path).status_code == 404


def test_report_md_allowed_desktop() -> None:
    client = desktop_app.app.test_client()
    # 200 если reports/report.md существует, иначе 404 — но не 500 и не утечка
    assert client.get("/reports/report.md").status_code in (200, 404)


@pytest.fixture()
def evil_symlink(tmp_path):
    """Симлинк внутри reports на внешний файл; пропускается без прав (Windows)."""
    outside = tmp_path / "outside_secret.csv"
    outside.write_text("secret,data\n1,2\n", encoding="utf-8")
    link = Path(desktop_app.REPORTS_DIR) / "_test_evil_link.csv"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("нет прав на создание симлинка (Windows без developer mode)")
    yield link
    if link.is_symlink():
        link.unlink()


def test_symlink_escape_blocked_desktop(evil_symlink) -> None:
    client = desktop_app.app.test_client()
    response = client.get("/reports/_test_evil_link.csv")
    assert response.status_code == 404
    assert b"secret" not in response.data


# --- web-приложение (требует torch) ------------------------------------------


@pytest.fixture(scope="module")
def web_module():
    pytest.importorskip("torch")
    from web import app as webapp

    return webapp


@pytest.mark.parametrize("path", TRAVERSAL_PATHS)
def test_traversal_blocked_web(web_module, path) -> None:
    web_module.STATE.clear()
    client = web_module.app.test_client()
    assert client.get(path).status_code == 404


def test_report_md_allowed_web(web_module) -> None:
    client = web_module.app.test_client()
    assert client.get("/reports/report.md").status_code in (200, 404)


def test_symlink_escape_blocked_web(web_module, evil_symlink) -> None:
    client = web_module.app.test_client()
    response = client.get("/reports/_test_evil_link.csv")
    assert response.status_code == 404
    assert b"secret" not in response.data
