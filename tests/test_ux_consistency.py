"""NF-10: UX Consistency — UI десктопа визуально идентичен веб-дашборду.

Архитектура thin-client: оба приложения рендерят ОДИН шаблон
web/templates/index.html (единые CSS/JS/разметка). Тесты доказывают
идентичность DOM-скелета, стилей и скриптов; различия допустимы только
в нативных элементах (меню/диалоги/трей/toast — вне HTML) и в данных.
"""
from __future__ import annotations

import re
from html.parser import HTMLParser
from pathlib import Path

import desktop_app
from web import app as web_app

ROOT = Path(__file__).resolve().parent.parent
VOID = {"input", "br", "img", "meta", "link", "hr", "source", "area", "base", "col", "embed", "track", "wbr"}


class Skeleton(HTMLParser):
    """DOM-скелет: (tag, id, classes) без текстов/значений; option сворачивается."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.items: list[tuple] = []
        self._last_option = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "option":
            # число пунктов селектора метрик зависит от загруженных данных
            if not self._last_option:
                self.items.append(("option*", "", ""))
            self._last_option = True
            return
        self._last_option = False
        classes = " ".join(sorted((attrs.get("class") or "").split()))
        self.items.append((tag, attrs.get("id") or "", classes))

    def handle_endtag(self, tag):
        if tag != "option":
            self._last_option = False


def _get_index(app) -> str:
    with app.test_client() as client:
        response = client.get("/")
        assert response.status_code == 200
        return response.get_data(as_text=True)


def _block(html: str, tag: str) -> str:
    match = re.search(rf"<{tag}[^>]*>(.*?)</{tag}>", html, re.DOTALL)
    assert match, f"нет <{tag}>"
    return match.group(1)


def test_both_apps_use_same_template_file() -> None:
    desktop_template = (
        Path(desktop_app.app.template_folder) / "index.html"
    ).resolve()
    web_template = (
        Path(web_app.app.root_path) / web_app.app.template_folder / "index.html"
    ).resolve()
    assert desktop_template == web_template
    assert desktop_template == (ROOT / "web" / "templates" / "index.html").resolve()


def test_dom_skeleton_identical() -> None:
    web_html = _get_index(web_app.app)
    desktop_html = _get_index(desktop_app.app)
    web_skel, desktop_skel = Skeleton(), Skeleton()
    web_skel.feed(web_html)
    desktop_skel.feed(desktop_html)
    assert web_skel.items == desktop_skel.items


def test_styles_identical() -> None:
    assert _block(_get_index(web_app.app), "style") == _block(
        _get_index(desktop_app.app), "style"
    )


def test_scripts_identical() -> None:
    # единственная Jinja-подстановка в JS — FEATURE_LABELS; словари совпадают
    assert desktop_app.METRIC_LABELS == web_app.METRIC_LABELS
    web_scripts = re.findall(r"<script[^>]*>(.*?)</script>", _get_index(web_app.app), re.DOTALL)
    desk_scripts = re.findall(r"<script[^>]*>(.*?)</script>", _get_index(desktop_app.app), re.DOTALL)
    assert web_scripts == desk_scripts


def test_desktop_only_ui_hidden_by_default() -> None:
    """Нативные надстройки не меняют веб-вид: скрыты, пока десктоп не включит."""
    html = _get_index(desktop_app.app)
    assert 'id="modeBadge" style="display:none"' in html
    assert 'id="fullcycleCard" style="display:none"' in html
    # баннер fallback показывается только по ?fallback= (десктопный сценарий)
    assert 'class="fallback-banner" id="fallbackBanner"' in html
    assert "fallback-banner show" not in html


def test_default_metric_selector_identical() -> None:
    """До загрузки данных селектор метрик одинаков (NF-10)."""
    assert desktop_app._default_metrics() == web_app._default_metrics()


def test_no_separate_desktop_stylesheet_or_template() -> None:
    assert not (ROOT / "web" / "templates" / "desktop.html").exists()
    assert not (ROOT / "web" / "static").exists()  # весь CSS/JS inline в общем шаблоне
