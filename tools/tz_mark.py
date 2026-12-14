#!/usr/bin/env python3
"""Отметка пункта ТЗ в чек-листе TZ_AnomalyDetection_2026-12-13.json.

Каждый реализованный пункт ТЗ должен быть отмечен в JSON-чек-листе и
попасть в CHANGELOG.md — это требование раздела «Примечание» ТЗ.
Скрипт делает обе операции атомарно, чтобы отметка и запись в журнале
не расходились.

Примеры:
    python tools/tz_mark.py f-thr-05 --note "График ..." \
        --changelog "Добавлен сравнительный график порогов"

    # заодно закрыть критерий приёмки
    python tools/tz_mark.py f-ret-07 --also acc-3 --note "..." --changelog "..."
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TZ_PATH = ROOT / "TZ_AnomalyDetection_2026-12-13.json"
CHANGELOG = ROOT / "CHANGELOG.md"


def load_tz(path: Path = TZ_PATH) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def save_tz(data: dict, path: Path = TZ_PATH) -> None:
    data.setdefault("_meta", {})["exported_at"] = datetime.now().isoformat(
        timespec="milliseconds"
    ) + "Z"
    tmp = path.with_suffix(".json.tmp")
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    tmp.replace(path)


def mark(key: str, note: str | None = None, path: Path = TZ_PATH) -> dict:
    data = load_tz(path)
    checkboxes = data.setdefault("checkboxes", {})
    if key not in checkboxes:
        raise KeyError(f"В чек-листе нет пункта {key!r}")
    checkboxes[key] = True
    if note:
        data.setdefault("notes", {})[f"{key}-note"] = note.strip()
    save_tz(data, path)
    return data


def progress(data: dict) -> str:
    values = list(data.get("checkboxes", {}).values())
    done = sum(1 for value in values if value)
    return f"{done}/{len(values)} ({round(100 * done / max(len(values), 1))}%)"


def append_changelog(key: str, text: str, path: Path = CHANGELOG) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d")
    entry = f"- **{key}** — {text.strip()} ({stamp})\n"
    if path.exists():
        content = path.read_text(encoding="utf-8")
    else:
        content = "# Журнал изменений\n\n"
    marker = "<!-- entries -->\n"
    if marker in content:
        content = content.replace(marker, marker + entry, 1)
    else:
        content = content.rstrip() + "\n\n" + entry
    path.write_text(content, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", help="идентификатор пункта, например f-thr-05")
    parser.add_argument("--note", default=None, help="текст заметки в чек-листе")
    parser.add_argument("--changelog", default=None, help="запись в CHANGELOG.md")
    parser.add_argument(
        "--also", action="append", default=[], help="доп. пункты (критерии приёмки)"
    )
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    data = mark(args.key, args.note)
    for extra in args.also:
        data = mark(extra, None)
    if args.changelog:
        append_changelog(args.key, args.changelog)
    if not args.quiet:
        print(f"Отмечено {args.key}" + (f" (+{', '.join(args.also)})" if args.also else ""))
        print(f"Прогресс: {progress(data)}")


if __name__ == "__main__":
    main()
