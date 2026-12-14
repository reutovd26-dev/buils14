"""NF-01: Docker-развёртывание одной командой (app + Prometheus + Grafana + node_exporter).

Docker-демон в окружении разработки недоступен, поэтому контракт
проверяется статически: Dockerfile (multi-stage, non-root, healthcheck),
docker-compose.yml (сервисы/порты/volumes/healthcheck), конфигурация
Prometheus и провижининг Grafana. CI (NF-02) собирает образ и запускает
`docker compose config` на раннере с Docker.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from config import Config, apply_runtime_env

ROOT = Path(__file__).resolve().parent.parent


def _compose() -> dict:
    return yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))


# ---------- Dockerfile ----------


def test_dockerfile_multistage_and_nonroot() -> None:
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert text.count("\nFROM ") + text.startswith("FROM ") >= 2
    assert "AS builder" in text and "AS runtime" in text
    assert "python:3.11-slim" in text
    assert "USER app" in text
    assert "HEALTHCHECK" in text and "/api/health" in text
    assert "EXPOSE 5000" in text
    assert '"0.0.0.0"' in text  # слушает все интерфейсы контейнера
    assert "download.pytorch.org/whl/cpu" in text  # без CUDA-библиотек
    assert "COPY --from=builder /opt/venv /opt/venv" in text


def test_dockerignore_excludes_heavy_and_secret_paths() -> None:
    text = (ROOT / ".dockerignore").read_text(encoding="utf-8")
    for token in (".git", ".venv", "__pycache__", "build", "dist", "tests", ".env"):
        assert token in text


# ---------- docker-compose ----------


def test_compose_has_all_required_services() -> None:
    compose = _compose()
    assert set(compose["services"]) >= {"app", "prometheus", "grafana", "node_exporter"}


def test_compose_app_build_ports_healthcheck_env() -> None:
    app = _compose()["services"]["app"]
    assert app["build"]["context"] == "."
    assert "5000:5000" in app["ports"]
    assert app["environment"]["TZ_PROMETHEUS_URL"] == "http://prometheus:9090"
    assert "/api/health" in " ".join(app["healthcheck"]["test"])
    assert any("models" in volume for volume in app["volumes"])
    assert app["restart"] == "unless-stopped"


def test_compose_monitoring_images_are_pinned() -> None:
    services = _compose()["services"]
    for name in ("prometheus", "grafana", "node_exporter"):
        image = services[name]["image"]
        assert ":" in image and not image.endswith(":latest"), name


def test_compose_grafana_provisioning_and_ports() -> None:
    grafana = _compose()["services"]["grafana"]
    assert "3000:3000" in grafana["ports"]
    assert grafana["environment"]["GF_SECURITY_ADMIN_USER"] == "admin"
    joined = " ".join(grafana["volumes"])
    assert "/etc/grafana/provisioning" in joined
    assert "/var/lib/grafana/dashboards" in joined


def test_prometheus_scrapes_app_metrics_and_node_exporter() -> None:
    config = yaml.safe_load(
        (ROOT / "docker" / "prometheus" / "prometheus.yml").read_text(encoding="utf-8")
    )
    jobs = {job["job_name"]: job for job in config["scrape_configs"]}
    assert jobs["anomaly-detector"]["metrics_path"] == "/metrics"
    targets = jobs["anomaly-detector"]["static_configs"][0]["targets"]
    assert "app:5000" in targets
    assert "node_exporter:9100" in jobs["node"]["static_configs"][0]["targets"]


def test_grafana_datasource_and_dashboard_provisioned() -> None:
    datasource = yaml.safe_load(
        (
            ROOT / "docker" / "grafana" / "provisioning" / "datasources" / "prometheus.yml"
        ).read_text(encoding="utf-8")
    )
    source = datasource["datasources"][0]
    assert source["type"] == "prometheus"
    assert source["url"] == "http://prometheus:9090"
    assert source["isDefault"] is True

    provider = yaml.safe_load(
        (
            ROOT / "docker" / "grafana" / "provisioning" / "dashboards" / "dashboards.yml"
        ).read_text(encoding="utf-8")
    )
    assert provider["providers"][0]["options"]["path"] == "/var/lib/grafana/dashboards"


def test_grafana_dashboard_is_valid_and_uses_prometheus_metrics() -> None:
    dashboard = json.loads(
        (ROOT / "docker" / "grafana" / "dashboards" / "anomaly-detector.json").read_text(
            encoding="utf-8"
        )
    )
    assert dashboard["uid"] == "anomaly-detector"
    assert len(dashboard["panels"]) >= 6
    expressions = " ".join(
        target["expr"]
        for panel in dashboard["panels"]
        for target in panel.get("targets", [])
    )
    for metric in (
        "anomaly_score",
        "reconstruction_error",
        "inference_latency_seconds_bucket",
        "alerts_sent_total",
    ):
        assert metric in expressions


def test_compose_config_valid_if_docker_available() -> None:
    docker = shutil.which("docker")
    if not docker:
        pytest.skip("docker CLI недоступен в окружении")
    result = subprocess.run(
        [docker, "compose", "config", "--quiet"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


# ---------- окружение ----------


def test_runtime_env_overrides_prometheus_url(monkeypatch) -> None:
    monkeypatch.setenv("TZ_PROMETHEUS_URL", "http://prometheus:9090/")
    config = apply_runtime_env(Config())
    assert config.prometheus_url == "http://prometheus:9090"


def test_runtime_env_keeps_defaults_without_env(monkeypatch) -> None:
    monkeypatch.delenv("TZ_PROMETHEUS_URL", raising=False)
    monkeypatch.delenv("TZ_PROMETHEUS_TIMEOUT", raising=False)
    config = Config()
    default = config.prometheus_url
    assert apply_runtime_env(config).prometheus_url == default
