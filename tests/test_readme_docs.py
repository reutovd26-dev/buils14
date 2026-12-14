"""NF-07: полная английская документация README_EN.md + взаимные ссылки RU/EN.

Проверяется, что оба README существуют, ссылаются друг на друга, что русская
версия не содержит гомоглифов и невидимых символов, что английская версия
действительно на английском языке (кириллица допустима только в именах
файлов документации), что разделы RU и EN зеркальны и что документация
упоминает все модули, добавленные при доработке.
"""
from __future__ import annotations

import re
import unicodedata
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
README_RU = ROOT / "README.md"
README_EN = ROOT / "README_EN.md"

# Смешанные слова: кириллица + латиница в одном токене — признак гомоглифов.
HOMOGLYPH_RE = re.compile(
    r"[А-Яа-яЁё]+[A-Za-z]+[А-Яа-яЁё]*|[А-Яа-яЁё]*[A-Za-z]+[А-Яа-яЁё]+"
)
CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")

NEW_MODULE_MARKERS = (
    "ingestion",
    "threshold",
    "drift",
    "retrain",
    "interpret",
    "alerting",
    "services",
    "desktop",
    "openapi",
    "metrics",
    "docker compose",
    "github actions",
)

API_MARKERS = (
    "/api/health",
    "/api/detect",
    "/api/openapi.json",
    "/api/docs",
    "/metrics",
    "/v1/metrics",
    "/api/retrain",
)


def _read(path: Path) -> str:
    assert path.exists(), f"отсутствует {path.name}"
    return path.read_text(encoding="utf-8")


def _invisible_chars(text: str) -> list[str]:
    return [
        char
        for char in text
        if unicodedata.category(char) in {"Cf", "Cc"} and char not in "\n\t\r"
    ]


def _doc_links(text: str) -> list[str]:
    return re.findall(r"`(docs/[^`]+)`", text)


def test_readme_files_exist_and_cross_linked() -> None:
    ru = _read(README_RU)
    en = _read(README_EN)
    assert "README_EN.md" in ru, "русский README должен ссылаться на английскую версию"
    assert "README.md" in en, "английский README должен ссылаться на русскую версию"
    assert "English version" in ru
    assert "Русская версия" in en


def test_readme_ru_has_no_homoglyphs_or_invisible_chars() -> None:
    text = _read(README_RU)
    assert not HOMOGLYPH_RE.findall(text), (
        "в README.md есть слова со смешанной кириллицей и латиницей (гомоглифы)"
    )
    assert not _invisible_chars(text), "в README.md есть невидимые символы"


def test_readme_en_is_english() -> None:
    text = _read(README_EN)
    for line in text.splitlines():
        if "docs/" in line or "Русская версия" in line:
            continue  # имена файлов и подпись переключателя языка — кириллицей
        assert not CYRILLIC_RE.search(line), (
            f"в английской версии найдена кириллица вне имён файлов: {line!r}"
        )
    assert not _invisible_chars(text)


def test_readme_sections_are_mirrored() -> None:
    ru_headings = re.findall(r"^## .+$", _read(README_RU), re.MULTILINE)
    en_headings = re.findall(r"^## .+$", _read(README_EN), re.MULTILINE)
    assert len(ru_headings) == len(en_headings)
    assert len(ru_headings) >= 15


@pytest.mark.parametrize("marker", NEW_MODULE_MARKERS)
def test_readme_documents_new_modules(marker: str) -> None:
    text = _read(README_EN).lower()
    assert marker in text, f"README_EN.md не упоминает {marker!r}"


@pytest.mark.parametrize("marker", API_MARKERS)
def test_readme_documents_api_endpoints(marker: str) -> None:
    assert marker in _read(README_EN)
    assert marker in _read(README_RU)


def test_readme_doc_links_point_to_existing_files() -> None:
    for readme in (README_RU, README_EN):
        for link in _doc_links(_read(readme)):
            assert (ROOT / link).exists(), f"{readme.name}: битая ссылка {link}"


def test_readme_contains_quick_start_and_results() -> None:
    ru = _read(README_RU)
    en = _read(README_EN)
    assert "docker compose up" in ru and "docker compose up" in en
    assert "6 480" in ru and "6 480" in en
    assert "latency" in en.lower() and "латентности" in ru
