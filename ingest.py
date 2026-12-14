#!/usr/bin/env python3
"""CLI сбора телеметрии из внешних источников (F-ING-05).

Примеры::

    # Проверить подключение к Prometheus
    python ingest.py --source prometheus --check

    # Снять последний час метрик и сохранить CSV
    python ingest.py --source prometheus --url http://localhost:9090 --start -1h

    # Разобрать сохранённый OTLP-пакет (JSON) в CSV
    python ingest.py --source otlp --file otlp_dump.json --out data/otlp.csv

    # Нормализовать уже выгруженный CSV к минутной сетке
    python ingest.py --source csv --file raw.csv --out data/telemetry.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import pandas as pd

from config import Config
from src.ingestion import (
    IngestError,
    PrometheusClient,
    fetch_prometheus,
    finalize_frame,
    ingest_otlp_file,
    load_mapping_file,
    load_queries_file,
    load_scales_file,
    write_csv,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Сбор телеметрии из Prometheus / OpenTelemetry и выгрузка в CSV"
    )
    parser.add_argument(
        "--source",
        choices=["prometheus", "otlp", "csv"],
        required=True,
        help="источник данных",
    )
    parser.add_argument(
        "--out",
        default=str(BASE_DIR / "data" / "telemetry_ingested.csv"),
        help="путь к выходному CSV",
    )
    parser.add_argument("--file", default=None, help="входной файл для otlp/csv")
    parser.add_argument("--append", action="store_true", help="дописать в существующий CSV")
    parser.add_argument(
        "--report",
        default=str(BASE_DIR / "reports" / "ingest_report.json"),
        help="куда сохранить JSON-отчёт о сборе",
    )
    parser.add_argument("--service", default=None, help="имя сервиса для столбца service")
    parser.add_argument("--allow-missing", action="store_true", help="не падать при отсутствии метрик")

    prom = parser.add_argument_group("Prometheus")
    prom.add_argument("--url", default=None, help="URL Prometheus (по умолчанию из config.py)")
    prom.add_argument("--start", default="-1h", help="начало: ISO 8601 или -1h")
    prom.add_argument("--end", default="now", help="конец: ISO 8601 или now")
    prom.add_argument("--step", default=None, help="шаг выборки, например 60s")
    prom.add_argument("--timeout", type=float, default=None, help="таймаут запроса, с")
    prom.add_argument("--queries", default=None, help="JSON-файл с PromQL-запросами")
    prom.add_argument("--check", action="store_true", help="только проверить подключение")

    otlp = parser.add_argument_group("OTLP / маппинг")
    otlp.add_argument("--mapping", default=None, help="JSON-файл маппинга внешних имён")
    otlp.add_argument("--scales", default=None, help="JSON-файл коэффициентов единиц")
    parser.add_argument("--json", action="store_true", help="печатать отчёт как JSON")
    return parser


def _apply_overrides(cfg: Config, args: argparse.Namespace) -> None:
    if args.url:
        cfg.prometheus_url = args.url
    if args.timeout:
        cfg.prometheus_timeout = args.timeout
    if args.mapping:
        cfg.metric_mapping.update(load_mapping_file(args.mapping))
    if args.scales:
        cfg.metric_scales.update(load_scales_file(args.scales))


def _print_report(report: dict, out_path: Path | None = None) -> None:
    resample = report.get("resample", {})
    print(f"Источник: {report.get('source')}")
    if report.get("url"):
        print(f"Prometheus: {report['url']} ({report.get('start')} — {report.get('end')})")
    print(f"Строк: {report.get('rows', 0)}")
    print(
        "Ресемплинг: "
        f"{resample.get('rows_in', 0)} → {resample.get('rows_out', 0)} точек, "
        f"пропусков {resample.get('missing_cells', 0)}, "
        f"заполнено {resample.get('filled_cells', 0)}, "
        f"разрывов {resample.get('gap_runs', 0)} "
        f"(макс. {resample.get('largest_gap_minutes', 0)} мин)"
    )
    absent = resample.get("absent_features") or []
    if absent:
        print("Нет данных по признакам: " + ", ".join(absent))
    warnings_list = report.get("warnings") or []
    for warning in warnings_list[:10]:
        print(f"  ! {warning}")
    if out_path:
        print(f"CSV: {out_path}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = Config()
    cfg.ensure_dirs()
    _apply_overrides(cfg, args)

    if args.check:
        if args.source != "prometheus":
            print("Флаг --check поддерживается только для Prometheus", file=sys.stderr)
            return 2
        client = PrometheusClient(
            base_url=cfg.prometheus_url,
            timeout=cfg.prometheus_timeout,
            bearer_token=cfg.prometheus_bearer_token,
        )
        result = client.test_connection()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result.get("ok") else 1

    try:
        out_path = Path(args.out)
        if args.source == "prometheus":
            queries = load_queries_file(args.queries) if args.queries else None
            frame, report = fetch_prometheus(
                cfg,
                start=args.start,
                end=args.end,
                step=args.step,
                service=args.service,
                queries=queries,
                allow_missing=args.allow_missing,
            )
        elif args.source == "otlp":
            if not args.file:
                print("Для --source otlp нужен --file с OTLP JSON", file=sys.stderr)
                return 2
            frame, report = ingest_otlp_file(
                cfg,
                args.file,
                service=args.service,
                allow_missing=args.allow_missing,
            )
        else:  # csv
            if not args.file:
                print("Для --source csv нужен --file", file=sys.stderr)
                return 2
            raw = pd.read_csv(args.file)
            if "timestamp" not in raw.columns:
                raise IngestError("Во входном CSV нет столбца timestamp")
            frame, meta = finalize_frame(
                cfg, raw, service=args.service, allow_missing=args.allow_missing
            )
            report = {
                "source": "csv",
                "generated_at": report_time(),
                "file": str(args.file),
                "rows": int(len(frame)),
                "resample": meta,
                "warnings": list(meta.get("warnings", [])),
            }
    except (IngestError, ValueError) as exc:
        print(f"Ошибка сбора данных: {exc}", file=sys.stderr)
        return 1

    written = write_csv(frame, out_path, append=args.append)
    report["output"] = written
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        _print_report(report, out_path)
        print(f"Отчёт: {report_path}")
        print(
            "Дальше: python train.py --data "
            f"{out_path} --arch mlp --epochs 100"
        )
    return 0


def report_time() -> str:
    from datetime import datetime

    return datetime.now().isoformat(timespec="seconds")


if __name__ == "__main__":
    raise SystemExit(main())
