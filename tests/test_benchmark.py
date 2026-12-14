"""NF-04: бенчмарк латентности инференса (окно 30 точек, CPU).

Проверяются: корректность процентилей (p50 ≤ p95 ≤ p99), критерий
p99 ≤ 100 мс для ONNX- и PyTorch-бэкендов, генерация JSON/Markdown-отчётов
с таблицей и код возврата ``--check``.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

import benchmark
from benchmark import (
    DEFAULT_THRESHOLD_MS,
    _make_input,
    render_markdown,
    run_benchmark,
    save_reports,
    summarize,
)


def test_summarize_percentiles_are_monotonic() -> None:
    samples = [0.001] * 60 + [0.002] * 30 + [0.01] * 10
    result = summarize(samples, batch=1, threshold_ms=DEFAULT_THRESHOLD_MS)
    assert result["runs"] == 100
    assert result["p50_ms"] <= result["p95_ms"] <= result["p99_ms"]
    assert result["min_ms"] <= result["mean_ms"] <= result["max_ms"]
    assert result["passed"] is True


def test_summarize_fails_when_p99_exceeds_threshold() -> None:
    result = summarize([0.2] * 10, batch=1, threshold_ms=0.1)
    assert result["passed"] is False
    assert result["p99_ms"] > result["threshold_ms"]


def test_make_input_is_deterministic_and_shaped() -> None:
    first = _make_input("mlp", 30, 13, 1, seed=7)
    second = _make_input("mlp", 30, 13, 1, seed=7)
    assert first.shape == (1, 30 * 13)
    np.testing.assert_array_equal(first, second)
    assert _make_input("lstm", 30, 13, 4, seed=7).shape == (4, 30, 13)


@pytest.mark.parametrize("backend", ["onnx", "torch"])
def test_run_benchmark_meets_p99_budget(backend: str) -> None:
    result = run_benchmark(backend=backend, runs=20, warmup=3, batch=1)
    item = result["backends"][backend]
    assert item["runs"] == 20
    assert item["p99_ms"] <= DEFAULT_THRESHOLD_MS
    assert item["passed"] is True
    assert result["status"] == "PASS"
    assert result["window"] == 30
    assert item["p50_ms"] <= item["p95_ms"] <= item["p99_ms"]


def test_render_markdown_contains_table_and_verdict() -> None:
    result = run_benchmark(backend="onnx", runs=10, warmup=2)
    text = render_markdown(result)
    assert "# Бенчмарк латентности инференса" in text
    assert "| Бэкенд |" in text and "| onnx |" in text
    assert "p99, мс" in text and "✅" in text
    assert "Критерий выполнен" in text


def test_save_reports_writes_json_and_markdown(tmp_path) -> None:
    result = run_benchmark(backend="onnx", runs=10, warmup=2)
    json_path, md_path = save_reports(result, tmp_path / "bench")
    assert json_path.exists() and md_path.exists()
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["status"] == "PASS"
    assert "onnx" in data["backends"]
    assert "| onnx |" in md_path.read_text(encoding="utf-8")


def test_main_check_mode_returns_zero_and_writes_reports(tmp_path, capsys) -> None:
    out = tmp_path / "latency"
    code = benchmark.main(
        ["--backend", "onnx", "--runs", "10", "--warmup", "2", "--out", str(out), "--check"]
    )
    assert code == 0
    captured = capsys.readouterr()
    assert "Критерий выполнен" in captured.out
    assert out.with_suffix(".json").exists()
    assert out.with_suffix(".md").exists()
