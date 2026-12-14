"""NF-03: автогенерация OpenAPI-спецификации из Flask-приложения.

Спецификация строится по ``app.url_map``: каждый зарегистрированный маршрут
попадает в ``paths`` автоматически (включая новые эндпоинты, добавленные
позже). Из docstring'ов берутся summary/description, из конвертеров Flask —
типы path-параметров, из таблицы ниже — query-параметры и схемы тел запросов.

Эндпоинты:
    GET /api/openapi.json — спецификация OpenAPI 3.0.3;
    GET /api/docs          — самодостаточная HTML-страница документации
                             (без CDN: работает в офлайн-контуре и в
                             sandbox-предпросмотре).
"""
from __future__ import annotations

import inspect
import re
from typing import Any

OPENAPI_VERSION = "3.0.3"

TAGS = {
    "/api/detect": "Обнаружение",
    "/api/summary": "Дашборд",
    "/api/series": "Дашборд",
    "/api/anomalies": "Дашборд",
    "/api/quality": "Дашборд",
    "/api/sample": "Дашборд",
    "/api/load": "Данные",
    "/api/export": "Данные",
    "/api/threshold": "Порог",
    "/api/drift": "Дрейф",
    "/api/explain": "Интерпретируемость",
    "/api/services": "Мультисервисность",
    "/api/alerts": "Алертинг",
    "/api/sources": "Источники данных",
    "/v1/metrics": "Источники данных",
    "/api/retrain": "Переобучение",
    "/api/retrain/auto": "Переобучение",
    "/api/retrain/history": "Переобучение",
    "/metrics": "Мониторинг",
    "/api/docs": "Документация",
    "/api/openapi.json": "Документация",
    "/api/health": "Служебные",
    "/reports": "Отчёты",
    "/": "Дашборд",
}

# Query-параметры: путь → [(имя, тип, описание, обязательность)]
QUERY_PARAMS: dict[str, list[tuple[str, str, str, bool]]] = {
    "/api/series": [
        ("metric", "string", "Внутренний признак (cpu_percent, latency_p95_ms, ...)", False),
        ("range", "string", "Окно: all | day | week | <N>h", False),
        ("start", "string", "Начало диапазона ISO-8601", False),
        ("end", "string", "Конец диапазона ISO-8601", False),
        ("limit", "integer", "Максимум точек (100..5000)", False),
        ("service", "string", "Фильтр по сервису; all — без фильтра", False),
    ],
    "/api/summary": [("service", "string", "Фильтр по сервису", False)],
    "/api/anomalies": [("service", "string", "Фильтр по сервису", False)],
    "/api/explain": [
        ("t", "string", "Метка времени точки (ISO-8601)", True),
        ("top_k", "integer", "Число признаков в counterfactual (по умолчанию 3)", False),
        ("service", "string", "Сервис/модель", False),
    ],
    "/api/sample": [
        ("n", "integer", "Число последних точек (30..500)", False),
        ("service", "string", "Фильтр по сервису", False),
    ],
    "/api/alerts": [("limit", "integer", "Последние N записей журнала", False)],
    "/api/export": [("service", "string", "Фильтр по сервису", False)],
    "/api/drift": [("service", "string", "Фильтр по сервису", False)],
    "/api/detect": [("service", "string", "Модель сервиса (fallback default)", False)],
    "/api/retrain/history": [],
}

REQUEST_SCHEMAS = {
    "/api/detect": {
        "type": "object",
        "required": ["rows"],
        "properties": {
            "rows": {
                "type": "array",
                "items": {"type": "object", "additionalProperties": True},
                "description": "Точки телеметрии: timestamp + 10 метрик",
            },
            "service": {"type": "string", "description": "Имя сервиса"},
        },
    },
    "/api/load": {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Путь к CSV на сервере"},
            "content": {"type": "string", "description": "CSV-текст (base64/utf-8)"},
        },
    },
    "/api/threshold": {
        "type": "object",
        "properties": {
            "threshold": {"type": "number"},
            "mode": {"type": "string", "enum": ["auto", "quantile", "manual"]},
        },
    },
    "/api/retrain": {
        "type": "object",
        "properties": {
            "days": {"type": "integer", "description": "Глубина train-выборки, дней"},
            "service": {"type": "string"},
        },
    },
}

_PATH_PARAM = re.compile(r"<(?:(\w+):)?(\w+)>")


def _convert_path(rule: str) -> tuple[str, list[dict]]:
    params: list[dict] = []

    def repl(match: re.Match[str]) -> str:
        converter, name = match.group(1), match.group(2)
        schema_type = "integer" if converter == "int" else "string"
        params.append(
            {
                "name": name,
                "in": "path",
                "required": True,
                "schema": {"type": schema_type},
            }
        )
        return "{" + name + "}"

    return _PATH_PARAM.sub(repl, rule), params


def _tag_for(path: str) -> str:
    best = "/"
    for prefix in TAGS:
        if path == prefix or path.startswith(prefix.rstrip("/") + "/"):
            if len(prefix) > len(best):
                best = prefix
    return TAGS.get(best, "Прочее")


def _summary(app, endpoint: str, method: str, path: str) -> tuple[str, str]:
    func = app.view_functions.get(endpoint)
    doc = inspect.getdoc(func) if func is not None else None
    if doc:
        lines = [line.strip() for line in doc.splitlines() if line.strip()]
        summary = lines[0]
        description = "\n".join(lines[1:])
        return summary[:180], description
    return f"{method} {path}", ""


def build_spec(app, version: str = "1.0.0") -> dict:
    """Собрать OpenAPI-спецификацию по текущим маршрутам Flask."""
    paths: dict[str, dict] = {}
    for rule in sorted(app.url_map.iter_rules(), key=lambda r: str(r)):
        path, path_params = _convert_path(str(rule))
        if path.startswith("/static/"):
            continue
        methods = sorted(rule.methods - {"HEAD", "OPTIONS"})
        if not methods:
            continue
        for method in methods:
            summary, description = _summary(app, rule.endpoint, method, path)
            operation: dict[str, Any] = {
                "tags": [_tag_for(path)],
                "summary": summary,
                "operationId": f"{method.lower()}_{rule.endpoint}",
                "responses": {
                    "200": {"description": "Успешный ответ"},
                    "400": {"description": "Некорректный запрос",
                            "content": {"application/json": {
                                "schema": {"$ref": "#/components/schemas/Error"}}}},
                },
            }
            if description:
                operation["description"] = description
            if path_params:
                operation["parameters"] = list(path_params)
            extra = [
                {
                    "name": name,
                    "in": "query",
                    "required": required,
                    "description": text,
                    "schema": {"type": kind},
                }
                for name, kind, text, required in QUERY_PARAMS.get(path, [])
            ]
            if extra:
                operation.setdefault("parameters", []).extend(extra)
            if method in ("POST", "PUT", "PATCH"):
                schema = REQUEST_SCHEMAS.get(path, {"type": "object"})
                operation["requestBody"] = {
                    "required": True,
                    "content": {"application/json": {"schema": schema}},
                }
            paths.setdefault(path, {})[method.lower()] = operation

    spec = {
        "openapi": OPENAPI_VERSION,
        "info": {
            "title": "Anomaly Detection in Telemetry — REST API",
            "version": version,
            "description": (
                "API системы обнаружения аномалий в телеметрии: инференс "
                "автоэнкодера, интерпретируемость, дрейф, алертинг, "
                "переобучение и мультисервисные модели. Спецификация "
                "генерируется автоматически из Flask url_map."
            ),
        },
        "servers": [{"url": "/"}],
        "tags": [{"name": name} for name in sorted(set(TAGS.values()))],
        "paths": paths,
        "components": {
            "schemas": {
                "Error": {
                    "type": "object",
                    "properties": {"error": {"type": "string"}},
                }
            }
        },
    }
    return spec


DOCS_HTML = """<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>API — Anomaly Detection</title>
<style>
  :root { color-scheme: light dark; }
  * { box-sizing: border-box; }
  body { margin: 0; font: 15px/1.5 -apple-system, "Segoe UI", Roboto, sans-serif;
         background: #0f172a; color: #e2e8f0; }
  header { padding: 28px 32px; background: #111c33; border-bottom: 1px solid #24324d; }
  h1 { margin: 0 0 6px; font-size: 24px; }
  .muted { color: #94a3b8; font-size: 13px; }
  main { display: flex; gap: 24px; padding: 24px 32px; align-items: flex-start; }
  nav { position: sticky; top: 24px; width: 300px; flex: 0 0 300px; max-height: 85vh;
        overflow: auto; background: #111c33; border: 1px solid #24324d; border-radius: 12px; }
  nav h2 { font-size: 12px; text-transform: uppercase; letter-spacing: .08em;
           color: #94a3b8; margin: 16px; }
  nav a { display: block; padding: 7px 16px; color: #cbd5e1; text-decoration: none;
          font-size: 13px; border-left: 3px solid transparent; }
  nav a:hover { background: #17233c; border-left-color: #38bdf8; }
  .method { display: inline-block; min-width: 54px; font-weight: 700; font-size: 11px;
            letter-spacing: .04em; }
  .get { color: #4ade80; } .post { color: #fbbf24; }
  .put, .patch { color: #a78bfa; } .delete { color: #f87171; }
  section { flex: 1; min-width: 0; }
  article { background: #111c33; border: 1px solid #24324d; border-radius: 12px;
            margin-bottom: 16px; overflow: hidden; }
  article > .head { padding: 14px 18px; display: flex; gap: 12px; align-items: baseline;
                    cursor: pointer; }
  article > .head:hover { background: #17233c; }
  article > .body { display: none; padding: 0 18px 18px; border-top: 1px solid #24324d; }
  article.open > .body { display: block; }
  .path { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-weight: 600; }
  .tag { font-size: 11px; color: #7dd3fc; background: #0b2942; padding: 2px 8px;
         border-radius: 999px; }
  p.desc { color: #cbd5e1; white-space: pre-wrap; margin: 12px 0; }
  h3 { font-size: 13px; text-transform: uppercase; letter-spacing: .06em;
       color: #94a3b8; margin: 16px 0 8px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; }
  th, td { text-align: left; padding: 6px 8px; border-bottom: 1px solid #24324d; }
  code { font-family: ui-monospace, monospace; background: #0b1222; padding: 1px 5px;
         border-radius: 4px; }
  pre { background: #0b1222; padding: 12px; border-radius: 8px; overflow: auto;
        font-size: 12px; }
  .empty { padding: 32px; color: #94a3b8; }
</style>
</head>
<body>
<header>
  <h1 id="title">Anomaly Detection — API</h1>
  <div class="muted"><span id="version"></span> · OpenAPI · спецификация:
    <a href="/api/openapi.json" style="color:#7dd3fc">/api/openapi.json</a></div>
</header>
<main>
  <nav><h2>Эндпоинты</h2><div id="nav"></div></nav>
  <section id="content"><div class="empty">Загрузка спецификации…</div></section>
</main>
<script>
async function load() {
  const res = await fetch('/api/openapi.json', {cache: 'no-store'});
  const spec = await res.json();
  document.getElementById('title').textContent = spec.info.title;
  document.getElementById('version').textContent = 'v' + spec.info.version;

  const groups = new Map();
  const nav = document.getElementById('nav');
  const content = document.getElementById('content');
  content.innerHTML = '';

  for (const [path, ops] of Object.entries(spec.paths)) {
    for (const [method, op] of Object.entries(ops)) {
      const tag = (op.tags && op.tags[0]) || 'Прочее';
      if (!groups.has(tag)) groups.set(tag, []);
      groups.get(tag).push({path, method, op});
    }
  }

  for (const [tag, items] of groups) {
    const heading = document.createElement('h2');
    heading.textContent = tag;
    heading.style.cssText = 'font-size:13px;text-transform:uppercase;letter-spacing:.08em;color:#94a3b8;margin:16px';
    nav.appendChild(heading);
    for (const {path, method, op} of items) {
      const id = method + '-' + path.replace(/[^a-zA-Z0-9]+/g, '-');
      const link = document.createElement('a');
      link.href = '#' + id;
      link.innerHTML = '<span class="method ' + method + '">' + method.toUpperCase() +
        '</span>' + path;
      link.onclick = (event) => {
        event.preventDefault();
        document.getElementById(id).scrollIntoView({behavior: 'smooth'});
        document.getElementById(id).classList.add('open');
      };
      nav.appendChild(link);

      const article = document.createElement('article');
      article.id = id;
      const head = document.createElement('div');
      head.className = 'head';
      head.innerHTML = '<span class="method ' + method + '">' + method.toUpperCase() +
        '</span><span class="path">' + path + '</span><span class="tag">' + tag + '</span>';
      head.onclick = () => article.classList.toggle('open');
      const body = document.createElement('div');
      body.className = 'body';

      const summary = document.createElement('p');
      summary.className = 'desc';
      summary.textContent = op.summary || '';
      body.appendChild(summary);
      if (op.description) {
        const desc = document.createElement('p');
        desc.className = 'desc';
        desc.textContent = op.description;
        body.appendChild(desc);
      }

      const params = op.parameters || [];
      if (params.length) {
        body.insertAdjacentHTML('beforeend', '<h3>Параметры</h3>');
        const table = document.createElement('table');
        table.innerHTML = '<tr><th>Имя</th><th>В</th><th>Тип</th><th>Описание</th></tr>' +
          params.map(p => '<tr><td><code>' + p.name + '</code></td><td>' + p['in'] +
            '</td><td>' + ((p.schema && p.schema.type) || '') + '</td><td>' +
            (p.description || '') + '</td></tr>').join('');
        body.appendChild(table);
      }

      if (op.requestBody) {
        body.insertAdjacentHTML('beforeend', '<h3>Тело запроса</h3><pre>' +
          JSON.stringify((op.requestBody.content['application/json'] || {}).schema || {}, null, 2) +
          '</pre>');
      }

      body.insertAdjacentHTML('beforeend', '<h3>Ответы</h3>');
      const responses = document.createElement('table');
      responses.innerHTML = '<tr><th>Код</th><th>Описание</th></tr>' +
        Object.entries(op.responses || {}).map(([code, r]) =>
          '<tr><td>' + code + '</td><td>' + (r.description || '') + '</td></tr>').join('');
      body.appendChild(responses);

      article.appendChild(head);
      article.appendChild(body);
      content.appendChild(article);
    }
  }
  if (!spec.paths || !Object.keys(spec.paths).length) {
    content.innerHTML = '<div class="empty">В спецификации нет эндпоинтов.</div>';
  }
}
load().catch(err => {
  document.getElementById('content').innerHTML =
    '<div class="empty">Не удалось загрузить /api/openapi.json: ' + err + '</div>';
});
</script>
</body>
</html>
"""


def docs_response():
    from flask import Response

    return Response(DOCS_HTML, mimetype="text/html; charset=utf-8")


def register_openapi(app, version: str = "1.0.0") -> None:
    """Подключить /api/openapi.json и /api/docs (идемпотентно)."""
    if "openapi_spec" in app.view_functions:
        return

    def _spec():
        from flask import jsonify

        return jsonify(build_spec(app, version))

    app.add_url_rule("/api/openapi.json", "openapi_spec", _spec)
    app.add_url_rule("/api/docs", "openapi_docs", docs_response)
