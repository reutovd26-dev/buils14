"""Общие настройки pytest: добавляем корень проекта в sys.path."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path, monkeypatch):
    """F-DSK-07: тесты не читают и не пишут реальный профиль настроек."""
    monkeypatch.setenv("TZ_SETTINGS_PATH", str(tmp_path / "settings.json"))
