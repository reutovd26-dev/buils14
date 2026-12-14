"""Профиль настроек десктоп-приложения (F-DSK-07).

Настройки хранятся в профиле пользователя:

* **Windows** — ``%APPDATA%\\AnomalyDetector\\settings.json``
  (fallback ``%LOCALAPPDATA%``);
* **Linux** — ``$XDG_CONFIG_HOME/anomaly-detector/settings.json``
  или ``~/.config/anomaly-detector/settings.json``;
* **macOS** — ``~/Library/Application Support/anomaly-detector/settings.json``.

``TZ_SETTINGS_PATH`` переопределяет путь (тесты, портативные сборки).
Чтение повреждённого/отсутствующего файла возвращает значения по умолчанию;
запись атомарная (tmp + replace), ошибка записи (read-only бандл) — False,
приложение продолжает работать с настройками в памяти.
"""
from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

DEFAULT_SETTINGS: dict = {
    "mode": None,                 # None — авто (F-DSK-05), "full" | "light"
    "minimize_to_tray": True,     # сворачивать в трей при закрытии (F-DSK-06)
    "last_data": None,            # последний открытый CSV
    "window": {"width": 1440, "height": 920},
}


def settings_path() -> Path:
    """Путь файла настроек в профиле пользователя (по платформе)."""
    override = os.environ.get("TZ_SETTINGS_PATH")
    if override:
        return Path(override)
    if sys.platform.startswith("win"):
        base = os.environ.get("APPDATA") or os.environ.get("LOCALAPPDATA")
        if base:
            return Path(base) / "AnomalyDetector" / "settings.json"
        return Path.home() / "AppData" / "Roaming" / "AnomalyDetector" / "settings.json"
    if sys.platform == "darwin":
        return (
            Path.home()
            / "Library"
            / "Application Support"
            / "anomaly-detector"
            / "settings.json"
        )
    base = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(base) / "anomaly-detector" / "settings.json"


def load_settings() -> dict:
    """Настройки, дополненные значениями по умолчанию (файл важнее)."""
    defaults = copy.deepcopy(DEFAULT_SETTINGS)
    try:
        data = json.loads(settings_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return defaults
    if not isinstance(data, dict):
        return defaults
    merged = {**defaults, **data}
    window = data.get("window")
    merged["window"] = {
        **defaults["window"],
        **(window if isinstance(window, dict) else {}),
    }
    return merged


def save_settings(patch: dict) -> bool:
    """Сливает патч с текущими настройками и атомарно записывает файл."""
    current = load_settings()
    for key, value in patch.items():
        if key == "window" and isinstance(value, dict):
            current["window"] = {**current["window"], **value}
        else:
            current[key] = value
    path = settings_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(current, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        tmp.replace(path)
        return True
    except OSError:
        return False
