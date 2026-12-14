# syntax=docker/dockerfile:1.7
# NF-01: multi-stage сборка. builder ставит зависимости в venv,
# runtime получает только venv + код (без компиляторов и кешей pip).

FROM python:3.11-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:${PATH}"

# PyTorch ставим отдельно с CPU-индекса: в образе не нужны CUDA-библиотеки
# (экономия ~2 ГБ). Остальные зависимости — из requirements.txt.
COPY requirements.txt ./
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.2" \
    && pip install -r requirements.txt


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PATH="/opt/venv/bin:${PATH}" \
    TZ=UTC

# Непривилегированный пользователь (uid фиксирован для volume-прав).
RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /app --shell /usr/sbin/nologin app

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv

# Код и ресурсы. Данные/модели/отчёты можно переопределить volume'ами.
COPY config.py ./
COPY web ./web
COPY src ./src
COPY desktop_app.py ./
COPY data/telemetry.csv ./data/telemetry.csv
COPY models ./models
COPY reports ./reports

RUN mkdir -p /app/data /app/models /app/reports \
    && chown -R app:app /app

USER app

EXPOSE 5000

# Healthcheck без curl: slim-образ содержит только Python.
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:5000/api/health', timeout=4)"

CMD ["python", "web/app.py", "--host", "0.0.0.0", "--port", "5000"]
