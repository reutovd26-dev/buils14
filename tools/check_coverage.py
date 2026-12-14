#!/usr/bin/env python
"""NF-06: проверка покрытия новых модулей (≥ 80%).

Читает JSON-отчёт coverage.py (``pytest --cov-report=coverage.json``) и
проверяет, что каждый модуль, добавленный при доработке системы, покрыт
тестами не менее чем на ``--min`` процентов (по умолчанию 80), а также что
агрегированное покрытие проекта не ниже порога.

Использование::

    python -m pytest --cov=... --cov-report=json:coverage.json
    python tools/check_coverage.py coverage.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Модули, реализованные в рамках ТЗ (F-ING, F-THR, F-RET, F-INT, F-ALR,
# F-MSV, F-DSK, NF-03, NF-05). Базовые модули Build1 (data/model/train/
# generator/evaluate/metrics) в перечень не входят — они существовали до
# доработки, но попадают в агрегированный показатель.
NEW_MODULES: tuple[str, ...] = (
    "src/alerting/__init__.py",
    "src/alerting/channels.py",
    "src/alerting/cooldown.py",
    "src/alerting/history.py",
    "src/alerting/manager.py",
    "src/alerting/router.py",
    "src/alerting/toast.py",
    "src/checkpoint.py",
    "src/desktop_settings.py",
    "src/drift.py",
    "src/ingestion/__init__.py",
    "src/ingestion/mapping.py",
    "src/ingestion/otlp.py",
    "src/ingestion/pipeline.py",
    "src/ingestion/prometheus.py",
    "src/ingestion/resample.py",
    "src/ingestion/timeparse.py",
    "src/interpret.py",
    "src/observability.py",
    "src/openapi.py",
    "src/retrain.py",
    "src/services.py",
    "src/threshold.py",
    "config.py",
    "desktop_app.py",
    "desktop_window.py",
)
DEFAULT_MIN = 80.0


def check_coverage(
    data: dict,
    minimum: float = DEFAULT_MIN,
    modules: tuple[str, ...] = NEW_MODULES,
) -> dict:
    """Вернуть отчёт ``{"ok": bool, "modules": [...], "total": float}``."""
    files = data.get("files", {})
    rows: list[dict] = []
    ok = True
    for name in modules:
        info = files.get(name)
        if info is None:
            rows.append({"module": name, "percent": None, "covered": 0, "total": 0,
                         "status": "MISSING"})
            ok = False
            continue
        summary = info.get("summary", {})
        percent = float(summary.get("percent_covered", 0.0))
        covered = int(summary.get("covered_lines", 0))
        total = int(summary.get("num_statements", 0))
        status = "OK" if percent >= minimum else "LOW"
        if status != "OK":
            ok = False
        rows.append({"module": name, "percent": percent, "covered": covered,
                     "total": total, "status": status})
    total_percent = float(data.get("totals", {}).get("percent_covered", 0.0))
    if total_percent < minimum:
        ok = False
    return {"ok": ok, "modules": rows, "total": total_percent, "minimum": minimum}


def render_report(report: dict) -> str:
    lines = [
        f"Покрытие новых модулей (порог {report['minimum']:g}%):",
        "",
        "| Модуль | Покрытие | Строк | Статус |",
        "|---|---:|---:|:---:|",
    ]
    for row in report["modules"]:
        percent = "—" if row["percent"] is None else f"{row['percent']:.1f}%"
        lines.append(
            f"| {row['module']} | {percent} | {row['covered']}/{row['total']} | "
            f"{row['status']} |"
        )
    lines += [
        "",
        f"Агрегированное покрытие: {report['total']:.1f}% "
        f"(порог {report['minimum']:g}%)",
        "ИТОГ: " + ("OK" if report["ok"] else "FAIL"),
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Проверка покрытия новых модулей")
    parser.add_argument("coverage_json", nargs="?", default="coverage.json",
                        help="JSON-отчёт coverage.py")
    parser.add_argument("--min", type=float, default=DEFAULT_MIN,
                        help="минимальное покрытие, %% (по умолчанию 80)")
    args = parser.parse_args(argv)

    path = Path(args.coverage_json)
    if not path.exists():
        print(f"Отчёт покрытия не найден: {path}", file=sys.stderr)
        return 2
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        print(f"Некорректный JSON отчёта покрытия: {exc}", file=sys.stderr)
        return 2

    report = check_coverage(data, args.min)
    print(render_report(report))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
