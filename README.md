# Система обнаружения аномалий в телеметрии программных систем на основе нейросетевого автоэнкодера

**English version: [README_EN.md](README_EN.md)**

Программно-информационная система, которая выявляет аномалии в метриках
работоспособности программной системы (телеметрии) по ошибке реконструкции
нейросетевого автоэнкодера. Проект выполнен в рамках дипломной работы.

Система проходит полный цикл: генерация телеметрии → обучение автоэнкодера на
нормальном поведении → расчёт оценки аномальности → подбор порога → отчёт с
метриками и графиками → интерактивный веб-дашборд.

## Возможности

- Автоэнкодер двух архитектур: **MLP** (полносвязный) и **LSTM** (рекуррентный).
- Скользящие окна по временному ряду, стандартизация признаков по train-выборке.
- Обучение только на нормальных окнах, ранняя остановка, ReduceLROnPlateau.
- Автоматический подбор порога по F1-мере на валидации или по квантилю.
- Точечные метрики (precision, recall, F1, ROC-AUC, PR-AUC) в двух режимах:
  строгом и с допуском на «хвост» окна после аномалии.
- Событийные метрики: доля обнаруженных инцидентов, задержка обнаружения,
  число ложных тревог.
- Сравнение с базовой моделью Isolation Forest.
- Объяснение аномалий: топ-3 признака, сильнее всего исказивших окно.
- Веб-дашборд с графиками, KPI и таблицей событий; REST API для онлайн-проверки.
- Генератор синтетической телеметрии с 7 типами аномалий и разметкой.
- Автотесты (pytest) и одна команда для запуска всего цикла.

### Модули, добавленные при доработке

- **Интеграция с внешними источниками** (`src/ingestion/`): Prometheus
  (`/api/v1/query_range`), приёмник OTLP/HTTP (`POST /v1/metrics`), маппинг
  внешних имён метрик во внутренние признаки, ресемплинг к минутному
  разрешению с обработкой пропусков, CLI `ingest.py` для выгрузки в CSV.
- **Динамический порог** (`src/threshold.py`): Rolling Stats, EWMA,
  Rolling Quantile; конфигурация через CLI и `config.py`.
- **Детекция дрейфа** (`src/drift.py`): PSI и критерий Колмогорова–Смирнова,
  отчёт `/api/drift` с рекомендацией по переобучению.
- **Автопереобучение** (`src/retrain.py`): выборка за последние N дней,
  обучение с ранней остановкой, атомарная замена модели при улучшении F1
  не менее чем на 1%, автоэкспорт ONNX, история версий, REST API и GUI.
- **Интерпретируемость** (`src/interpret.py`): матрица вклада признаков во
  времени, counterfactual-анализ, модальное окно с heatmap и графиком
  «оригинал vs реконструкция».
- **Алертинг** (`src/alerting/`): Telegram, Email, Generic Webhook,
  cooldown-политика, маршрутизация правилами, журнал отправленных
  уведомлений, нативные toast-уведомления в десктопе.
- **Мультисервисность** (`src/services.py`): отдельные модели
  `models/{service}/model.onnx`, fallback-модель `models/default/model.onnx`,
  параметр `service` в API и селектор сервиса в дашборде.
- **Десктопное приложение** (`desktop_window.py`): нативное окно pywebview,
  меню «Файл / Вид / Настройки / Справка», системные диалоги, полный цикл
  одной кнопкой, режимы «Полный» и «Лёгкий», системный трей, профиль
  пользователя, fallback на браузер.
- **Наблюдаемость** (`src/observability.py`): метрики Prometheus
  (`anomaly_score`, `reconstruction_error`, `inference_latency_seconds`,
  `alerts_sent_total`, `alerts_suppressed_total`) и OpenAPI-спецификация.
- **Развёртывание**: `docker compose up` (app + Prometheus + Grafana +
  node_exporter), multi-stage Dockerfile, CI/CD в GitHub Actions
  (lint → test → ONNX → Docker → GHCR).

## Быстрый старт

Требования: Python 3.10–3.13 (64-bit, рекомендуется 3.12), 4 ГБ оперативной
памяти (лучше 8 ГБ).

```bash
# 1. Клонировать репозиторий
git clone https://github.com/reutovd26-dev/Build13.git
cd Build13

# 2. Создать виртуальное окружение и установить зависимости
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Запустить полный цикл (генерация -> обучение -> обнаружение -> отчёт)
python run_all.py

# 4. Открыть дашборд
python web/app.py
# http://localhost:5000
```

### Docker Compose (одна команда)

```bash
docker compose up --build
# Приложение:  http://localhost:5000
# Prometheus:  http://localhost:9090
# Grafana:     http://localhost:3000 (admin / admin)
# node_exporter: http://localhost:9100/metrics
```

Состав стенда: `app` (Flask + ONNX/PyTorch), `prometheus`, `grafana` с
преднастроенным дашбордом и `node_exporter`. Данные, модели и отчёты
монтируются из каталогов `data/`, `models/`, `reports/`.

### Настольное приложение (Windows, без PyTorch)

Если модель уже обучена (`models/default/model.onnx` и
`models/default/model_onnx.json` есть в репозитории), можно запустить
дашборд одной командой — PyTorch не требуется, модель работает через
ONNX Runtime:

```bat
cd C:\projects\Build13
.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt
.venv\Scripts\python.exe desktop_window.py
```

`desktop_window.py` открывает **отдельное окно приложения** (не браузер)
с меню «Файл / Вид / Настройки / Справка»: открыть CSV, сохранить отчёт,
запустить полный цикл, настроить алерты, выйти. Весь интерфейс дашборда
(графики, KPI, события, онлайн-проверка) работает внутри окна. Если оконный
режим недоступен (нет pywebview/WebView2), приложение автоматически
откроется в браузере. Принудительно в браузере: `python desktop_app.py` или
`python desktop_window.py --browser`.

Либо двойным щелчком по `start.bat` (при первом запуске сам создаст `.venv`
и поставит зависимости через `install.bat`). Приложение откроет отдельное окно
(или браузер http://127.0.0.1:5000, если оконный режим недоступен). В `requirements-desktop.txt`
зависимость `onnxruntime` уже указана — отдельная установка не нужна.

`requirements-desktop.txt` — облегчённый набор только для дашборда
(numpy, pandas, flask, onnxruntime), без PyTorch. Полный `requirements.txt`
нужен лишь для обучения и полного цикла `run_all.py`.

Полный цикл на CPU занимает около 1–3 минут (зависит от процессора).
Если данные и модель уже есть, шаги можно пропустить:

```bash
python run_all.py --skip-generate --skip-train
```

## Пошаговый запуск

| Шаг | Команда | Результат |
|---|---|---|
| Генерация телеметрии | `python generate_data.py --days 21` | `data/telemetry.csv` |
| Обучение модели | `python train.py --arch mlp --epochs 100` | `models/default/model.pt`, `models/default/train_info.json` |
| Обнаружение аномалий | `python detect.py` | `reports/detections.csv`, `reports/summary.json` |
| Оценка и отчёт | `python evaluate.py` | `reports/report.md`, графики, `metrics.json` |
| Дашборд | `python web/app.py --port 5000` | http://localhost:5000 |
| Сравнение MLP/LSTM | `python experiments.py --epochs 40` | `reports/experiments/` |
| Тесты | `pytest` | 540+ тестов |

### Полезные параметры

```bash
# Обучить LSTM с окном 60 минут и сохранить в отдельный файл
python train.py --arch lstm --window 60 --epochs 40 --out models/lstm.pt

# Сервис-специфичная модель (F-MSV-05): данные фильтруются по столбцу service,
# чекпоинт сохраняется в models/checkout/model.pt
python train.py --service checkout --data data/telemetry.csv
python export_onnx.py --service checkout   # ONNX для десктопа: models/checkout/model.onnx

# Обнаружение с ручным порогом
python detect.py --model models/lstm.pt --threshold 0.8

# Обнаружение с порогом по квантилю 0.999
python detect.py --threshold quantile

# Отчёт без обучения Isolation Forest (экономит память)
python evaluate.py --no-baseline

# Выгрузка телеметрии из Prometheus в CSV
python ingest.py --source prometheus --start 2026-12-01 --end 2026-12-07 --output data/prom.csv
```

## Формат входных данных

CSV с минутным разрешением. Обязательные столбцы:

| Столбец | Описание |
|---|---|
| `timestamp` | момент времени (ISO 8601), шаг — 1 минута |
| `cpu_percent` | загрузка CPU, % |
| `memory_mb` | используемая память, МБ |
| `latency_p95_ms` | 95-й перцентиль задержки, мс |
| `request_rate_rps` | интенсивность запросов, rps |
| `error_rate_pct` | доля ошибок, % |
| `queue_size` | размер очереди |
| `disk_io_mbs` | интенсивность дискового ввода-вывода, МБ/с |
| `gc_pause_ms` | длительность GC-пауз, мс |
| `thread_pool_busy_pct` | занятость пула потоков, % |
| `network_kb_s` | сетевой трафик, КБ/с |

Необязательные столбцы: `is_anomaly` (0/1 — разметка для оценки качества),
`anomaly_type`, `anomaly_id`, `service`. Если разметки нет, система всё равно
посчитает оценки аномальности, но метрики качества будут недоступны.

Поле `service` — это только подпись сервиса в наборе данных. Система
анализирует телеметрию из CSV-файла и **не подключается к живым
микросервисам**: ни опросов по сети, ни проверок внешних адресов она
не выполняет. `/api/health` сообщает состояние самого дашборда (загружены
ли данные и модель), а не стороннего сервиса.

## Источники данных: Prometheus и OpenTelemetry

Модуль `src/ingestion/` подключает внешние источники телеметрии:

- **Prometheus**: запросы `/api/v1/query_range`, таймауты, маппинг внешних
  имён метрик во внутренние признаки (`config.py`), пересчёт единиц
  измерения. CLI: `python ingest.py --source prometheus ...`.
- **OTLP/HTTP**: приёмник `POST /v1/metrics` принимает
  `ExportMetricsServiceRequest`, буферизует точки и применяет их к
  текущему датафрейму.
- **Ресемплинг**: приведение к минутному разрешению, заполнение пропусков
  (`gap_limit`, `gap_method`).
- **Веб-интерфейс**: страница «Источники данных» с тестом подключения,
  настройкой Prometheus и OTLP, загрузкой данных.

## Динамический порог и дрейф

Три метода динамического порога в `src/threshold.py`:

- `rolling_stats` — скользящие среднее и стандартное отклонение
  (`μ + k·σ`);
- `ewma` — экспоненциально взвешенное скользящее среднее;
- `rolling_quantile` — скользящий квантиль.

Параметры задаются через CLI (`--threshold-mode`, `--threshold-window`,
`--threshold-alpha`) и в `config.py`. Модуль `src/drift.py` детектирует
концептуальный дрейф по PSI и критерию Колмогорова–Смирнова; отчёт
`GET /api/drift` возвращает `{drift_detected, severity, recommendation}`.

## Автоматическое переобучение

`src/retrain.py` и REST API:

- выборка за последние N дней (`--days`, по умолчанию 7), окна с аномалиями
  отбрасываются при обучении;
- обучение кандидата с ранней остановкой и сравнение F1 с текущей моделью
  на единой holdout-выборке;
- атомарная замена чекпоинта только при относительном улучшении F1
  не менее чем на 1% (`min_f1_improvement`);
- автоэкспорт ONNX после замены, история версий в `models/history/`
  с метаданными (f1_old, f1_new, f1_gain, created_at);
- `POST /api/retrain` (async), `GET /api/retrain/<task_id>`,
  `GET /api/retrain/<task_id>/stream` (SSE-прогресс) и GUI с loss-кривой.

## Алертинг

Каналы: Telegram Bot, Email (SMTP), Generic Webhook, нативные toast-уведомления
в десктопе. Cooldown-политика подавляет повторы по паре
`(service, anomaly_type)`. Правила маршрутизации настраиваются в `config.py`
(`alert_routes`) и через `TZ_ALERT_ROUTES`. Дашборд содержит страницу
настройки алертов и журнал отправленных уведомлений.

## Мультисервисная архитектура

Модели хранятся отдельно: `models/{service_name}/model.onnx`; при отсутствии
сервис-специфичной модели используется fallback `models/default/model.onnx`.
`POST /api/detect` принимает параметр `service` и маршрутизирует запрос к
модели сервиса. В дашборде есть глобальный селектор сервиса, фильтрующий все
графики, KPI и события. CLI обучения поддерживает флаг `--service`.

## REST API дашборда

| Метод | Адрес | Назначение |
|---|---|---|
| GET | `/api/health` | проверка работоспособности и наличия модели |
| GET | `/api/summary` | KPI, порог, период, архитектура |
| GET | `/api/series?metric=cpu_percent&range=24h` | ряд метрики и оценки аномальности |
| GET | `/api/anomalies` | список обнаруженных эпизодов |
| POST | `/api/detect` | онлайн-оценка новых точек телеметрии (параметр `service`) |
| GET | `/api/explain` | вклад признаков и counterfactual для аномалии |
| GET | `/api/drift` | отчёт о дрейфе данных |
| GET | `/api/services` | список сервисов и моделей |
| POST | `/api/load` | загрузка CSV с телеметрией |
| POST | `/api/threshold` | изменение порога |
| GET | `/api/export` | экспорт результатов в CSV |
| GET/POST | `/api/alerts`, `/api/alerts/config`, `/api/alerts/test`, `/api/alerts/clear` | настройка и журнал алертов |
| GET/POST | `/api/sources`, `/api/sources/test`, `/api/sources/ingest`, `/api/sources/otlp/apply` | источники данных |
| POST | `/v1/metrics` | приём метрик OTLP/HTTP |
| POST | `/api/retrain` | запуск переобучения (async) |
| GET | `/api/retrain/<task_id>` | статус задачи переобучения |
| GET | `/api/retrain/<task_id>/stream` | SSE-прогресс переобучения |
| GET | `/api/retrain/history` | история версий моделей |
| GET | `/api/openapi.json` | спецификация OpenAPI 3.0.3 |
| GET | `/api/docs` | Swagger-документация без CDN |
| GET | `/metrics` | метрики Prometheus |

Пример запроса к `/api/detect`:

```bash
curl -X POST http://localhost:5000/api/detect \
  -H "Content-Type: application/json" \
  -d '{"rows": [{"timestamp": "2026-12-07T00:00:00", "cpu_percent": 95, "memory_mb": 900,
                 "latency_p95_ms": 400, "request_rate_rps": 150, "error_rate_pct": 12,
                 "queue_size": 80, "disk_io_mbs": 50, "gc_pause_ms": 30,
                 "thread_pool_busy_pct": 95, "network_kb_s": 200}]}'
```

Для оценки одной точки нужно передать не менее `window` (по умолчанию 30)
последовательных точек — модель работает с окном, а не с отдельным значением.

### OpenAPI и метрики

- `GET /api/openapi.json` — спецификация OpenAPI 3.0.3, генерируется
  автоматически из маршрутов Flask: каждый новый эндпоинт попадает в `paths`
  без правок модуля.
- `GET /api/docs` — самодостаточная HTML-страница документации без внешних
  CDN (работает офлайн).
- `GET /metrics` — метрики в формате Prometheus:
  `anomaly_score`, `reconstruction_error`, `inference_latency_seconds`,
  `alerts_sent_total`, `alerts_suppressed_total`, а также HTTP-метрики.

## Результаты на демонстрационных данных

Модель MLP, окно 30 минут, тестовая выборка 6 480 точек:

| Метрика | Строго | С допуском |
|---|---:|---:|
| Precision | 0.457 | 1.000 |
| Recall | 0.945 | 0.945 |
| F1-мера | 0.616 | 0.972 |
| ROC-AUC | 0.978 | 0.997 |
| PR-AUC | 0.534 | 0.983 |

Обнаружено 9 из 9 событий аномалий, средняя задержка — 1.3 мин, ложных
тревог — 0. Isolation Forest на том же протоколе: F1 (с допуском) 0.308,
ROC-AUC 0.754.

### Бенчмарк латентности (NF-04)

Окно 30 точек, CPU, 300 прогонов:

| Бэкенд | p50, мс | p95, мс | p99, мс | p99 ≤ 100 мс |
|---|---:|---:|---:|:---:|
| ONNX Runtime | 0.009 | 0.014 | 0.023 | ✅ |
| PyTorch | 0.067 | 0.087 | 0.111 | ✅ |

Отчёты: `reports/latency_benchmark.json`, `reports/latency_benchmark.md`.
Запуск: `python benchmark.py --backend both --check`.

## Десктопное приложение

- **Нативный GUI** (pywebview) инкапсулирует весь функционал веб-дашборда.
- **Меню** «Файл / Вид / Настройки / Справка» со всеми функциями системы.
- **Системные диалоги** выбора файлов и сохранения отчётов (не браузерные).
- **Полный цикл одной кнопкой** с прогресс-баром и логами в реальном времени.
- **Два режима**: «Полный» (PyTorch) и «Лёгкий» (ONNX only), автопереключение.
- **Системный трей**: сворачивание и нативные toast-уведомления об аномалиях.
- **Профиль пользователя**: настройки сохраняются в `%APPDATA%` (Windows)
  или `~/.config` (Linux).
- **Fallback на браузер** при отсутствии WebView2/pywebview с уведомлением.
- **Автономный бандл**: `.exe`/AppImage через PyInstaller, размер ≤ 300 МБ
  (без PyTorch).

## Структура проекта

```
Build13/
├── config.py              # централизованная конфигурация (dataclass Config)
├── generate_data.py       # CLI генератора телеметрии
├── train.py               # CLI обучения
├── detect.py              # CLI обнаружения
├── evaluate.py            # CLI оценки и отчёта
├── run_all.py             # полный цикл одной командой
├── experiments.py         # сравнение MLP и LSTM
├── benchmark.py           # бенчмарк латентности (NF-04)
├── ingest.py              # выгрузка телеметрии из Prometheus/OTLP в CSV
├── desktop_app.py         # дашборд на ONNX (без PyTorch), режим браузера
├── desktop_window.py      # десктопное приложение: отдельное окно с меню
├── install.bat            # создание .venv и установка зависимостей приложения
├── install_full.bat       # доустановка пакетов обучения (torch и др.)
├── start.bat              # запуск приложения (окно; запасной режим — браузер)
├── train_and_start.bat    # полный цикл run_all.py + запуск приложения
├── requirements.txt
├── requirements-dev.txt
├── requirements-desktop.txt
├── pytest.ini
├── src/
│   ├── data.py            # загрузка, окна, масштабирование, разбиение
│   ├── generator.py       # синтетическая телеметрия с аномалиями
│   ├── model.py           # MLP- и LSTM-автоэнкодеры
│   ├── train.py           # цикл обучения и сохранение чекпоинта
│   ├── detect.py          # оценка реконструкции, порог, вклад признаков
│   ├── threshold.py       # динамические пороги (Rolling Stats, EWMA, Quantile)
│   ├── drift.py           # детекция дрейфа (PSI, Колмогоров–Смирнов)
│   ├── retrain.py         # автопереобучение и история версий
│   ├── interpret.py       # вклад признаков и counterfactual
│   ├── services.py        # реестр мультисервисных моделей
│   ├── observability.py   # метрики Prometheus
│   ├── openapi.py         # автогенерация OpenAPI 3.0.3
│   ├── metrics.py         # точечные и событийные метрики
│   ├── evaluate.py        # графики и markdown-отчёт
│   ├── checkpoint.py      # сохранение и загрузка чекпоинтов
│   ├── desktop_settings.py# профиль настроек десктопа
│   ├── ingestion/         # Prometheus, OTLP, маппинг, ресемплинг
│   └── alerting/          # каналы, cooldown, маршрутизация, журнал, toast
├── web/
│   ├── app.py             # Flask-дашборд и REST API
│   └── templates/index.html
├── tests/                 # pytest-тесты
├── tools/                 # tz_mark.py, check_coverage.py
├── data/telemetry.csv     # демонстрационный набор (21 день)
├── models/default/        # обученная модель и ONNX-экспорт
├── docker/                # конфигурация Prometheus и Grafana
├── docker-compose.yml     # стенд app + Prometheus + Grafana + node_exporter
├── .github/workflows/     # CI/CD и сборка десктопа
└── reports/               # отчёты и графики
```

## Документация

- [`ИНСТРУКЦИЯ_ЗАПУСКА.md`](ИНСТРУКЦИЯ_ЗАПУСКА.md) — краткая пошаговая
  инструкция по развёртыванию (4 сценария).
- [`docs/Развертывание_пошагово.md`](docs/Развертывание_пошагово.md) —
  подробное руководство по развёртыванию.
- `docs/Руководство_пользователя.md` — установка, запуск, сценарии работы,
  сообщения об ошибках.
- `docs/Руководство_программиста.md` — архитектура, модули, форматы данных,
  расширение системы.
- `docs/Тестирование_платформ.md` — cross-platform тестирование Windows и
  Linux.
- `docs/UX_консистентность.md` — соответствие интерфейса десктопа и
  веб-дашборда.
- `README_EN.md` — полная документация на английском языке.
- `CHANGELOG.md` — журнал изменений по пунктам ТЗ.

## Проверка качества

```bash
pip install -r requirements-dev.txt
pytest
```

Тесты покрывают генерацию данных, скользящие окна, масштабирование, модели,
подбор порога, метрики, интеграцию с источниками, дрейф, переобучение,
алертинг, мультисервисность, десктоп и сквозной конвейер
(генерация → обучение → обнаружение → отчёт). Покрытие новых модулей —
не менее 80% (проверяется `tools/check_coverage.py` в CI).

## CI/CD

`.github/workflows/ci.yml`: lint (flake8 + compileall) → тесты с coverage
≥ 80% → сборка ONNX → сборка Docker-образа со смоук-тестом → публикация
в GHCR (для основной ветки). `.github/workflows/desktop.yml` собирает
десктоп на Windows 10/11 и Ubuntu 22.04+ и проверяет AppImage.

## Если что-то не запускается

| Ошибка | Причина | Решение |
|---|---|---|
| `ModuleNotFoundError: No module named 'onnxruntime'` | в `.venv` не установлена зависимость для ONNX-модели | `.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt` или `.venv\Scripts\python.exe -m pip install onnxruntime` |
| `ModuleNotFoundError: No module named 'flask'` | не установлены зависимости дашборда | `.venv\Scripts\python.exe -m pip install -r requirements-desktop.txt` |
| `Файл данных не найден` | запущено не из папки проекта или нет `reports/detections.csv` | перейдите в папку проекта; при отсутствии отчёта выполните `python run_all.py` |
| Порт занят | на порту 5000 уже работает другое приложение | `python desktop_app.py --port 5001` |
| Пустой дашборд после запуска | не загружены данные или модель | откройте CSV через меню «Файл → Открыть» или выполните `python run_all.py` |

Журнал настольного приложения на Windows:
`%LOCALAPPDATA%\AnomalyDetector\app.log`.
