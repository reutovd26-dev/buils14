"""NF-06: инструмент проверки покрытия новых модулей (tools/check_coverage.py)."""
from __future__ import annotations

import json

from tools.check_coverage import DEFAULT_MIN, NEW_MODULES, check_coverage, main, render_report


def _coverage(percent: float, modules=NEW_MODULES) -> dict:
    files = {
        name: {
            "summary": {
                "percent_covered": percent,
                "covered_lines": int(percent),
                "num_statements": 100,
            }
        }
        for name in modules
    }
    return {"files": files, "totals": {"percent_covered": percent}}


def test_all_modules_above_threshold_passes() -> None:
    report = check_coverage(_coverage(85.0))
    assert report["ok"] is True
    assert report["total"] == 85.0
    assert all(row["status"] == "OK" for row in report["modules"])


def test_low_module_fails() -> None:
    data = _coverage(90.0)
    data["files"]["src/openapi.py"]["summary"]["percent_covered"] = 70.0
    report = check_coverage(data)
    assert report["ok"] is False
    low = next(row for row in report["modules"] if row["module"] == "src/openapi.py")
    assert low["status"] == "LOW"


def test_missing_module_fails() -> None:
    data = _coverage(90.0, modules=NEW_MODULES[1:])
    report = check_coverage(data)
    assert report["ok"] is False
    assert any(row["status"] == "MISSING" for row in report["modules"])


def test_total_below_threshold_fails() -> None:
    data = _coverage(90.0)
    data["totals"]["percent_covered"] = 50.0
    assert check_coverage(data)["ok"] is False


def test_custom_minimum() -> None:
    assert check_coverage(_coverage(75.0), minimum=70.0)["ok"] is True
    assert check_coverage(_coverage(75.0), minimum=80.0)["ok"] is False


def test_render_report_table() -> None:
    report = check_coverage(_coverage(90.0))
    text = render_report(report)
    assert "| Модуль | Покрытие |" in text
    assert "90.0%" in text
    assert "ИТОГ: OK" in text


def test_main_reads_json_and_returns_codes(tmp_path, capsys) -> None:
    good = tmp_path / "good.json"
    good.write_text(json.dumps(_coverage(95.0)), encoding="utf-8")
    assert main([str(good)]) == 0
    assert "ИТОГ: OK" in capsys.readouterr().out

    bad = tmp_path / "bad.json"
    data = _coverage(95.0)
    data["files"]["config.py"]["summary"]["percent_covered"] = 10.0
    bad.write_text(json.dumps(data), encoding="utf-8")
    assert main([str(bad)]) == 1


def test_main_missing_file_returns_2(tmp_path) -> None:
    assert main([str(tmp_path / "nope.json")]) == 2


def test_default_min_is_80() -> None:
    assert DEFAULT_MIN == 80.0
    assert "src/openapi.py" in NEW_MODULES
    assert "desktop_window.py" in NEW_MODULES
