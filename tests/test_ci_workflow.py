"""NF-02: CI/CD GitHub Actions (lint → test → build ONNX → docker → push GHCR).

Проверяется контракт workflow-файла: состав и порядок джобов, наличие
обязательных шагов, публикация образа в GHCR только вне pull request и
гарантия того, что глобально НЕ выставлен TZ_TRAY=0 (иначе в CI падают
тесты системного трея, которые подменяют pystray фейком).
"""
from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
WORKFLOW = ROOT / ".github" / "workflows" / "ci.yml"


def _workflow() -> dict:
    assert WORKFLOW.exists(), "отсутствует .github/workflows/ci.yml"
    return yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))


def _steps_text(job: dict) -> str:
    return "\n".join(str(step) for step in job["steps"])


def test_ci_workflow_exists_and_valid_yaml() -> None:
    data = _workflow()
    assert data.get("name")
    assert isinstance(data["jobs"], dict) and data["jobs"]


def test_ci_has_required_jobs_in_order() -> None:
    jobs = _workflow()["jobs"]
    assert set(jobs) >= {"lint", "test", "build-onnx", "docker"}
    assert set(jobs["docker"]["needs"]) == {"lint", "test", "build-onnx"}


def test_ci_triggers_on_push_pr_and_manual() -> None:
    # YAML 1.1 парсит ключ `on:` как булев True — учитываем оба варианта.
    data = _workflow()
    triggers = data.get(True) or data.get("on") or {}
    assert "push" in triggers
    assert "pull_request" in triggers
    assert "workflow_dispatch" in triggers


def test_lint_job_runs_flake8_and_compileall() -> None:
    text = _steps_text(_workflow()["jobs"]["lint"])
    assert "flake8" in text
    assert "compileall" in text


def test_test_job_runs_pytest_with_coverage_threshold() -> None:
    text = _steps_text(_workflow()["jobs"]["test"])
    assert "python -m pytest" in text
    assert "--cov=src" in text
    assert "--cov-fail-under=80" in text
    assert "coverage.xml" in text
    # NF-06: пер-модульная проверка покрытия новых модулей
    assert "tools/check_coverage.py" in text
    # NF-04: бенчмарк латентности с проверкой p99 <= 100 мс
    assert "benchmark.py" in text and "--check" in text


def test_build_onnx_job_exports_default_model() -> None:
    text = _steps_text(_workflow()["jobs"]["build-onnx"])
    assert "export_onnx.py --service default" in text
    assert "models/default/model.onnx" in text


def test_docker_job_builds_smokes_and_pushes_to_ghcr() -> None:
    job = _workflow()["jobs"]["docker"]
    text = _steps_text(job)
    assert "docker/build-push-action" in text
    assert "ghcr.io/" in text
    assert "secrets.GITHUB_TOKEN" in text
    assert "docker/setup-buildx-action" in text
    assert "docker run -d" in text and "/api/health" in text
    assert any((step.get("with") or {}).get("push") is True for step in job["steps"])


def test_docker_push_only_outside_pull_request() -> None:
    job = _workflow()["jobs"]["docker"]
    push_steps = [s for s in job["steps"] if (s.get("with") or {}).get("push") is True]
    assert push_steps, "нет шага публикации образа"
    for step in push_steps:
        assert step.get("if") == "github.event_name != 'pull_request'"


def test_permissions_allow_package_publishing() -> None:
    permissions = _workflow()["permissions"]
    assert permissions["contents"] == "read"
    assert permissions["packages"] == "write"


def test_ci_does_not_disable_tray_globally() -> None:
    """TZ_TRAY=0 глобально ломает тесты трея (они подменяют pystray)."""
    env = _workflow().get("env") or {}
    assert "TZ_TRAY" not in env


def test_desktop_workflow_still_present() -> None:
    """NF-09: кроссплатформенный desktop.yml не должен потеряться."""
    desktop = ROOT / ".github" / "workflows" / "desktop.yml"
    assert desktop.exists()
    text = desktop.read_text(encoding="utf-8")
    assert "windows-latest" in text and "ubuntu-22.04" in text
