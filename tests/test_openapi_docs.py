"""NF-03: OpenAPI/Swagger — автогенерация спецификации и /api/docs.

Спецификация должна собираться из Flask url_map (а не из ручного списка):
любой зарегистрированный маршрут автоматически попадает в paths.
Страница /api/docs самодостаточна (без CDN) и читает /api/openapi.json.
"""
from __future__ import annotations

import re

import pytest

import desktop_app
from src.openapi import build_spec, register_openapi
from web import app as webapp

_ANGLE = re.compile(r"<(?:\w+:)?(\w+)>")


def _routes(app) -> dict[str, set[str]]:
    routes: dict[str, set[str]] = {}
    for rule in app.url_map.iter_rules():
        path = _ANGLE.sub(lambda m: "{" + m.group(1) + "}", str(rule))
        if path.startswith("/static/"):
            continue
        methods = {m.lower() for m in rule.methods - {"HEAD", "OPTIONS"}}
        if methods:
            routes.setdefault(path, set()).update(methods)
    return routes


@pytest.fixture(params=["web", "desktop"])
def application(request):
    return webapp.app if request.param == "web" else desktop_app.app


def test_spec_is_valid_openapi(application) -> None:
    spec = build_spec(application, "1.0.0")
    assert spec["openapi"] == "3.0.3"
    assert spec["info"]["title"] and spec["info"]["version"] == "1.0.0"
    assert isinstance(spec["paths"], dict) and spec["paths"]
    assert "Error" in spec["components"]["schemas"]


def test_spec_auto_discovers_every_flask_route(application) -> None:
    spec = build_spec(application, "1.0.0")
    routes = _routes(application)
    assert set(spec["paths"]) == set(routes), (
        "расхождение автогенерации с url_map: "
        f"только в spec={set(spec['paths']) - set(routes)}, "
        f"только в Flask={set(routes) - set(spec['paths'])}"
    )
    for path, methods in routes.items():
        assert set(spec["paths"][path]) == methods, path


def test_operations_have_summary_ids_and_responses(application) -> None:
    spec = build_spec(application, "1.0.0")
    ids: list[str] = []
    for path, operations in spec["paths"].items():
        for method, op in operations.items():
            assert op["summary"], (path, method)
            assert op["operationId"], (path, method)
            assert "200" in op["responses"], (path, method)
            assert op["tags"], (path, method)
            ids.append(op["operationId"])
    assert len(ids) == len(set(ids)), "operationId должны быть уникальны"


def test_path_parameters_are_typed(application) -> None:
    spec = build_spec(application, "1.0.0")
    params = spec["paths"]["/reports/{filename}"]["get"]["parameters"]
    item = next(p for p in params if p["name"] == "filename")
    assert item["in"] == "path" and item["required"] is True
    assert item["schema"]["type"] == "string"


def test_query_parameters_and_request_body(application) -> None:
    spec = build_spec(application, "1.0.0")
    detect = spec["paths"]["/api/detect"]["post"]
    assert detect["requestBody"]["required"] is True
    assert "rows" in detect["requestBody"]["content"]["application/json"]["schema"]["properties"]
    assert any(p["name"] == "service" for p in detect.get("parameters", []))

    series = spec["paths"]["/api/series"]["get"]
    names = {p["name"] for p in series["parameters"]}
    assert {"metric", "range", "start", "end", "limit", "service"} <= names


def test_required_query_param_flag(application) -> None:
    spec = build_spec(application, "1.0.0")
    params = spec["paths"]["/api/explain"]["get"]["parameters"]
    t = next(p for p in params if p["name"] == "t")
    assert t["required"] is True


# ---------- HTTP-эндпоинты ----------


def test_openapi_json_endpoint(application) -> None:
    client = application.test_client()
    response = client.get("/api/openapi.json")
    assert response.status_code == 200
    assert response.is_json
    data = response.get_json()
    assert data["openapi"] == "3.0.3"
    assert "/api/detect" in data["paths"]


def test_docs_page_is_self_contained(application) -> None:
    client = application.test_client()
    response = client.get("/api/docs")
    assert response.status_code == 200
    assert response.headers["Content-Type"].startswith("text/html")
    html = response.get_data(as_text=True)
    assert "OpenAPI" in html
    assert "/api/openapi.json" in html
    # никаких внешних CDN: страница работает в офлайн-контуре
    assert "http://" not in html and "https://" not in html
    assert "<script" in html and "fetch(" in html


def test_register_is_idempotent() -> None:
    from flask import Flask

    app = Flask(__name__)
    register_openapi(app, "0.1")
    register_openapi(app, "0.1")
    rules = [r.rule for r in app.url_map.iter_rules() if r.rule in ("/api/docs", "/api/openapi.json")]
    assert sorted(rules) == ["/api/docs", "/api/openapi.json"]


def test_new_route_appears_without_touching_openapi_module() -> None:
    from flask import Flask, jsonify

    app = Flask(__name__)
    register_openapi(app, "1.0")

    @app.get("/api/new-feature")
    def new_feature():
        """Новая функция."""
        return jsonify({"ok": True})

    spec = build_spec(app, "1.0")
    assert "/api/new-feature" in spec["paths"]
    assert spec["paths"]["/api/new-feature"]["get"]["summary"] == "Новая функция."
