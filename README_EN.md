# Anomaly Detection System for Software Telemetry Based on a Neural Autoencoder

**Русская версия: [README.md](README.md)**

A software and information system that detects anomalies in the health
metrics of a software system (telemetry) using the reconstruction error of a
neural autoencoder. The project is developed as part of a graduation thesis.

The system runs the full cycle: telemetry generation → autoencoder training
on normal behaviour → anomaly score computation → threshold selection →
report with metrics and charts → interactive web dashboard.

## Features

- Two autoencoder architectures: **MLP** (fully connected) and **LSTM**
  (recurrent).
- Sliding windows over the time series, feature standardization fitted on the
  train split.
- Training only on normal windows, early stopping, ReduceLROnPlateau.
- Automatic threshold selection by F1 on validation or by quantile.
- Point-wise metrics (precision, recall, F1, ROC-AUC, PR-AUC) in two modes:
  strict and tolerant (allowing the post-anomaly "tail" of a window).
- Event metrics: share of detected incidents, detection latency, number of
  false alarms.
- Comparison with the Isolation Forest baseline.
- Anomaly explanations: top-3 features that distort the window the most.
- Web dashboard with charts, KPI and an event table; REST API for online
  scoring.
- Synthetic telemetry generator with 7 anomaly types and labels.
- Automated tests (pytest) and a single command to run the whole cycle.

### Modules added during the upgrade

- **External data sources** (`src/ingestion/`): Prometheus
  (`/api/v1/query_range`), an OTLP/HTTP receiver (`POST /v1/metrics`),
  mapping of external metric names to internal features, resampling to
  minute resolution with gap handling, and the `ingest.py` CLI for CSV
  export.
- **Dynamic threshold** (`src/threshold.py`): Rolling Stats, EWMA and
  Rolling Quantile; configurable via CLI and `config.py`.
- **Drift detection** (`src/drift.py`): PSI and the Kolmogorov–Smirnov test;
  the `/api/drift` report includes a retraining recommendation.
- **Automatic retraining** (`src/retrain.py`): a sample from the last N
  days, training with early stopping, atomic model replacement when F1
  improves by at least 1%, automatic ONNX export, version history, REST API
  and GUI.
- **Interpretability** (`src/interpret.py`): feature-contribution matrix
  over time, counterfactual analysis, and a modal window with a heatmap and
  an "original vs reconstruction" chart.
- **Alerting** (`src/alerting/`): Telegram, Email and Generic Webhook,
  cooldown policy, rule-based routing, a log of sent notifications, and
  native toast notifications in the desktop app.
- **Multi-service support** (`src/services.py`): per-service models
  `models/{service}/model.onnx`, a fallback model
  `models/default/model.onnx`, a `service` parameter in the API and a
  service selector in the dashboard.
- **Desktop application** (`desktop_window.py`): native pywebview window,
  "File / View / Settings / Help" menu, system dialogs, one-click full
  cycle, "Full" and "Light" modes, system tray, user profile, and browser
  fallback.
- **Observability** (`src/observability.py`): Prometheus metrics
  (`anomaly_score`, `reconstruction_error`, `inference_latency_seconds`,
  `alerts_sent_total`, `alerts_suppressed_total`) and an OpenAPI
  specification.
- **Deployment**: `docker compose up` (app + Prometheus + Grafana +
  node_exporter), a multi-stage Dockerfile, and GitHub Actions CI/CD
  (lint → test → ONNX → Docker → GHCR).

## Quick start

Requirements: Python 3.10–3.13 (64-bit, 3.12 recommended), 4 GB of RAM
(8 GB recommended).

```bash
# 1. Clone the repository
git clone https://github.com/reutovd26-dev/Build13.git
cd Build13

# 2. Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Run the full cycle (generate -> train -> detect -> report)
python run_all.py

# 4. Open the dashboard
python web/app.py
# http://localhost:5000
```

### Docker Compose (one command)

```bash
docker compose up --build
# App:           http://localhost:5000
# Prometheus:    http://localhost:9090
# Grafana:       http://localhost:3000 (admin / admin)
# node_exporter: http://localhost:9100/metrics
```

The stack consists of `app` (Flask + ONNX/PyTorch), `prometheus`, `grafana`
with a provisioned dashboard, and `node_exporter`. Data, models and reports
are mounted from the `data/`, `models/` and `reports/` directories.

### Desktop application (Windows, no PyTorch)

If the model is already trained (`models/default/model.onnx` and
`models/default/model_onnx.json` are present in the repository), the
dashboard can be launched with a single command — PyTorch is not required,
the model runs through ONNX Runtime:

```bat
cd C:\projects\Build13
.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt
.venv\Scripts\python.exe desktop_window.py
```

`desktop_window.py` opens a **separate application window** (not a browser)
with the "File / View / Settings / Help" menu: open a CSV file, save a
report, run the full cycle, configure alerts, exit. The whole dashboard UI
(charts, KPI, events, online scoring) works inside the window. If the
windowed mode is unavailable (no pywebview/WebView2), the application
automatically falls back to the browser. To force the browser mode, use
`python desktop_app.py` or `python desktop_window.py --browser`.

Alternatively, double-click `start.bat` (on first run it creates `.venv` and
installs dependencies via `install.bat`). The application opens the dashboard
in a browser at http://127.0.0.1:5000. `requirements-desktop.txt` already
includes `onnxruntime`, so no extra installation is needed.

`requirements-desktop.txt` is a lightweight dependency set for the dashboard
only (numpy, pandas, flask, onnxruntime), without PyTorch. The full
`requirements.txt` is needed only for training and the full `run_all.py`
cycle.

The full cycle takes about 1–3 minutes on CPU (depending on the processor).
If data and model already exist, the steps can be skipped:

```bash
python run_all.py --skip-generate --skip-train
```

## Step-by-step launch

| Step | Command | Result |
|---|---|---|
| Generate telemetry | `python generate_data.py --days 21` | `data/telemetry.csv` |
| Train the model | `python train.py --arch mlp --epochs 100` | `models/default/model.pt`, `models/default/train_info.json` |
| Detect anomalies | `python detect.py` | `reports/detections.csv`, `reports/summary.json` |
| Evaluate and report | `python evaluate.py` | `reports/report.md`, charts, `metrics.json` |
| Dashboard | `python web/app.py --port 5000` | http://localhost:5000 |
| Compare MLP/LSTM | `python experiments.py --epochs 40` | `reports/experiments/` |
| Tests | `pytest` | 540+ tests |

### Useful options

```bash
# Train an LSTM with a 60-minute window and save it to a separate file
python train.py --arch lstm --window 60 --epochs 40 --out models/lstm.pt

# Service-specific model (F-MSV-05): data is filtered by the service column,
# the checkpoint is saved to models/checkout/model.pt
python train.py --service checkout --data data/telemetry.csv
python export_onnx.py --service checkout   # ONNX for the desktop: models/checkout/model.onnx

# Detection with a manual threshold
python detect.py --model models/lstm.pt --threshold 0.8

# Detection with a 0.999 quantile threshold
python detect.py --threshold quantile

# Report without training Isolation Forest (saves memory)
python evaluate.py --no-baseline

# Export telemetry from Prometheus to CSV
python ingest.py --source prometheus --start 2026-12-01 --end 2026-12-07 --output data/prom.csv
```

## Input data format

CSV with minute resolution. Required columns:

| Column | Description |
|---|---|
| `timestamp` | point in time (ISO 8601), step — 1 minute |
| `cpu_percent` | CPU load, % |
| `memory_mb` | used memory, MB |
| `latency_p95_ms` | 95th percentile latency, ms |
| `request_rate_rps` | request rate, rps |
| `error_rate_pct` | error ratio, % |
| `queue_size` | queue size |
| `disk_io_mbs` | disk I/O throughput, MB/s |
| `gc_pause_ms` | GC pause duration, ms |
| `thread_pool_busy_pct` | thread pool utilization, % |
| `network_kb_s` | network traffic, KB/s |

Optional columns: `is_anomaly` (0/1 — labels for quality evaluation),
`anomaly_type`, `anomaly_id`, `service`. Without labels the system still
computes anomaly scores, but quality metrics are unavailable.

The `service` field is only a service label in the dataset. The system
analyzes telemetry from a CSV file and **does not connect to live
microservices**: it performs no network polling and no external address
checks. `/api/health` reports the state of the dashboard itself (whether
data and model are loaded), not of an external service.

## Data sources: Prometheus and OpenTelemetry

The `src/ingestion/` module connects external telemetry sources:

- **Prometheus**: `/api/v1/query_range` requests, timeouts, mapping of
  external metric names to internal features (`config.py`), unit conversion.
  CLI: `python ingest.py --source prometheus ...`.
- **OTLP/HTTP**: the `POST /v1/metrics` receiver accepts
  `ExportMetricsServiceRequest`, buffers points and applies them to the
  current dataframe.
- **Resampling**: conversion to minute resolution with gap filling
  (`gap_limit`, `gap_method`).
- **Web UI**: the "Data sources" page with a connection test, Prometheus and
  OTLP settings, and data loading.

## Dynamic threshold and drift

Three dynamic threshold methods in `src/threshold.py`:

- `rolling_stats` — rolling mean and standard deviation (`μ + k·σ`);
- `ewma` — exponentially weighted moving average;
- `rolling_quantile` — rolling quantile.

Parameters are configured via CLI (`--threshold-mode`, `--threshold-window`,
`--threshold-alpha`) and in `config.py`. The `src/drift.py` module detects
concept drift using PSI and the Kolmogorov–Smirnov test; the
`GET /api/drift` report returns `{drift_detected, severity, recommendation}`.

## Automatic retraining

`src/retrain.py` and the REST API:

- a sample from the last N days (`--days`, default 7), windows containing
  anomalies are excluded from training;
- the candidate is trained with early stopping and its F1 is compared with
  the current model on a shared holdout split;
- the checkpoint is replaced atomically only when F1 improves by at least
  1% (`min_f1_improvement`);
- ONNX is re-exported after replacement; version history is stored in
  `models/history/` with metadata (f1_old, f1_new, f1_gain, created_at);
- `POST /api/retrain` (async), `GET /api/retrain/<task_id>`,
  `GET /api/retrain/<task_id>/stream` (SSE progress) and a GUI with a live
  loss curve.

## Alerting

Channels: Telegram Bot, Email (SMTP), Generic Webhook, and native toast
notifications in the desktop app. The cooldown policy suppresses repeats for
the `(service, anomaly_type)` pair. Routing rules are configured in
`config.py` (`alert_routes`) and via `TZ_ALERT_ROUTES`. The dashboard has an
alert settings page and a log of sent notifications.

## Multi-service architecture

Models are stored separately: `models/{service_name}/model.onnx`. If a
service-specific model is missing, the fallback
`models/default/model.onnx` is used. `POST /api/detect` accepts a `service`
parameter and routes the request to the service model. The dashboard has a
global service selector that filters all charts, KPI and events. The training
CLI supports the `--service` flag.

## Dashboard REST API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/health` | health check and model availability |
| GET | `/api/summary` | KPI, threshold, period, architecture |
| GET | `/api/series?metric=cpu_percent&range=24h` | metric series and anomaly scores |
| GET | `/api/anomalies` | list of detected episodes |
| POST | `/api/detect` | online scoring of new telemetry points (`service` parameter) |
| GET | `/api/explain` | feature contributions and counterfactual for an anomaly |
| GET | `/api/drift` | data drift report |
| GET | `/api/services` | list of services and models |
| POST | `/api/load` | upload a telemetry CSV |
| POST | `/api/threshold` | change the threshold |
| GET | `/api/export` | export results to CSV |
| GET/POST | `/api/alerts`, `/api/alerts/config`, `/api/alerts/test`, `/api/alerts/clear` | alert settings and log |
| GET/POST | `/api/sources`, `/api/sources/test`, `/api/sources/ingest`, `/api/sources/otlp/apply` | data sources |
| POST | `/v1/metrics` | OTLP/HTTP metrics intake |
| POST | `/api/retrain` | start retraining (async) |
| GET | `/api/retrain/<task_id>` | retraining task status |
| GET | `/api/retrain/<task_id>/stream` | SSE retraining progress |
| GET | `/api/retrain/history` | model version history |
| GET | `/api/openapi.json` | OpenAPI 3.0.3 specification |
| GET | `/api/docs` | Swagger UI without CDN |
| GET | `/metrics` | Prometheus metrics |

Example request to `/api/detect`:

```bash
curl -X POST http://localhost:5000/api/detect \
  -H "Content-Type: application/json" \
  -d '{"rows": [{"timestamp": "2026-12-07T00:00:00", "cpu_percent": 95, "memory_mb": 900,
                 "latency_p95_ms": 400, "request_rate_rps": 150, "error_rate_pct": 12,
                 "queue_size": 80, "disk_io_mbs": 50, "gc_pause_ms": 30,
                 "thread_pool_busy_pct": 95, "network_kb_s": 200}]}'
```

To score a single point, at least `window` (30 by default) consecutive points
must be provided — the model operates on a window, not on an isolated value.

### OpenAPI and metrics

- `GET /api/openapi.json` — OpenAPI 3.0.3 specification generated
  automatically from the Flask routes: every new endpoint appears in `paths`
  without editing the module.
- `GET /api/docs` — self-contained HTML documentation page without external
  CDNs (works offline).
- `GET /metrics` — Prometheus metrics:
  `anomaly_score`, `reconstruction_error`, `inference_latency_seconds`,
  `alerts_sent_total`, `alerts_suppressed_total`, plus HTTP metrics.

## Results on the demo data

MLP model, 30-minute window, test split of 6 480 points:

| Metric | Strict | Tolerant |
|---|---:|---:|
| Precision | 0.457 | 1.000 |
| Recall | 0.945 | 0.945 |
| F1 | 0.616 | 0.972 |
| ROC-AUC | 0.978 | 0.997 |
| PR-AUC | 0.534 | 0.983 |

9 out of 9 anomaly events were detected, the average detection latency is
1.3 minutes, with 0 false alarms. Isolation Forest on the same protocol:
F1 (tolerant) 0.308, ROC-AUC 0.754.

### Latency benchmark (NF-04)

30-point window, CPU, 300 runs:

| Backend | p50, ms | p95, ms | p99, ms | p99 ≤ 100 ms |
|---|---:|---:|---:|:---:|
| ONNX Runtime | 0.009 | 0.014 | 0.023 | ✅ |
| PyTorch | 0.067 | 0.087 | 0.111 | ✅ |

Reports: `reports/latency_benchmark.json`, `reports/latency_benchmark.md`.
Run: `python benchmark.py --backend both --check`.

## Desktop application

- **Native GUI** (pywebview) that encapsulates the whole web dashboard.
- **Menu** "File / View / Settings / Help" with all system functions.
- **System dialogs** for opening files and saving reports (not browser
  dialogs).
- **One-click full cycle** with a progress bar and real-time logs.
- **Two modes**: "Full" (PyTorch) and "Light" (ONNX only), with automatic
  switching.
- **System tray**: minimize to tray and native toast notifications about
  anomalies.
- **User profile**: settings are stored in `%APPDATA%` (Windows) or
  `~/.config` (Linux).
- **Browser fallback** when WebView2/pywebview is unavailable, with a
  notification.
- **Standalone bundle**: `.exe`/AppImage via PyInstaller, size ≤ 300 MB
  (without PyTorch).

## Project structure

```
Build13/
├── config.py              # central configuration (dataclass Config)
├── generate_data.py       # telemetry generator CLI
├── train.py               # training CLI
├── detect.py              # detection CLI
├── evaluate.py            # evaluation and report CLI
├── run_all.py             # full cycle in one command
├── experiments.py         # MLP vs LSTM comparison
├── benchmark.py           # latency benchmark (NF-04)
├── ingest.py              # export telemetry from Prometheus/OTLP to CSV
├── desktop_app.py         # ONNX dashboard (no PyTorch), browser mode
├── desktop_window.py      # desktop application: window with menu
├── install.bat            # create .venv and install app dependencies
├── install_full.bat       # install training packages (torch, etc.)
├── start.bat              # launch the app (window; browser fallback)
├── train_and_start.bat    # full run_all.py cycle + launch
├── requirements.txt
├── requirements-dev.txt
├── requirements-desktop.txt
├── pytest.ini
├── src/
│   ├── data.py            # loading, windows, scaling, splitting
│   ├── generator.py       # synthetic telemetry with anomalies
│   ├── model.py           # MLP and LSTM autoencoders
│   ├── train.py           # training loop and checkpoint saving
│   ├── detect.py          # reconstruction score, threshold, contributions
│   ├── threshold.py       # dynamic thresholds (Rolling Stats, EWMA, Quantile)
│   ├── drift.py           # drift detection (PSI, Kolmogorov–Smirnov)
│   ├── retrain.py         # automatic retraining and version history
│   ├── interpret.py       # feature contributions and counterfactual
│   ├── services.py        # multi-service model registry
│   ├── observability.py   # Prometheus metrics
│   ├── openapi.py         # OpenAPI 3.0.3 generation
│   ├── metrics.py         # point-wise and event metrics
│   ├── evaluate.py        # charts and markdown report
│   ├── checkpoint.py      # checkpoint save/load
│   ├── desktop_settings.py# desktop settings profile
│   ├── ingestion/         # Prometheus, OTLP, mapping, resampling
│   └── alerting/          # channels, cooldown, routing, log, toast
├── web/
│   ├── app.py             # Flask dashboard and REST API
│   └── templates/index.html
├── tests/                 # pytest tests
├── tools/                 # tz_mark.py, check_coverage.py
├── data/telemetry.csv     # demo dataset (21 days)
├── models/default/        # trained model and ONNX export
├── docker/                # Prometheus and Grafana configuration
├── docker-compose.yml     # app + Prometheus + Grafana + node_exporter
├── .github/workflows/     # CI/CD and desktop builds
└── reports/               # reports and charts
```

## Documentation

- `docs/Руководство_пользователя.md` — installation, launch, usage
  scenarios, error messages (Russian).
- `docs/Руководство_программиста.md` — architecture, modules, data formats,
  extending the system (Russian).
- `docs/Тестирование_платформ.md` — cross-platform testing on Windows and
  Linux (Russian).
- `docs/UX_консистентность.md` — desktop and web UI consistency (Russian).
- `README.md` — full documentation in Russian.
- `CHANGELOG.md` — change log keyed by the specification checklist.

## Quality checks

```bash
pip install -r requirements-dev.txt
pytest
```

The tests cover data generation, sliding windows, scaling, models, threshold
selection, metrics, data-source integration, drift, retraining, alerting,
multi-service support, the desktop app and the end-to-end pipeline
(generation → training → detection → report). Coverage of the new modules is
at least 80% (checked by `tools/check_coverage.py` in CI).

## CI/CD

`.github/workflows/ci.yml`: lint (flake8 + compileall) → tests with coverage
≥ 80% → ONNX build → Docker image build with a smoke test → publication to
GHCR (for the default branch). `.github/workflows/desktop.yml` builds the
desktop app on Windows 10/11 and Ubuntu 22.04+ and verifies the AppImage.

## Troubleshooting

| Error | Cause | Solution |
|---|---|---|
| `ModuleNotFoundError: No module named 'onnxruntime'` | the ONNX dependency is not installed in `.venv` | `.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt` or `.venv\Scripts\python.exe -m pip install onnxruntime` |
| `ModuleNotFoundError: No module named 'flask'` | dashboard dependencies are not installed | `.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt` |
| `Data file not found` | launched outside the project folder or `reports/detections.csv` is missing | go to the project folder; if the report is missing, run `python run_all.py` |
| Port is busy | another application is already listening on port 5000 | `python desktop_app.py --port 5001` |
| Empty dashboard after launch | data or model is not loaded | open a CSV via "File → Open" or run `python run_all.py` |

The desktop application log on Windows is located at
`%LOCALAPPDATA%\AnomalyDetector\app.log`.
