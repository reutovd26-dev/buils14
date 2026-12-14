#!/usr/bin/env python
"""NF-04: бенчмарк латентности инференса (окно 30 точек, CPU).

Измеряет время одного инференса автоэнкодера для окна из 30 точек:
p50 / p95 / p99, среднее, минимум, максимум и пропускную способность.
Проверяется критерий ТЗ: **p99 ≤ 100 мс** на CPU.

Поддерживаются два бэкенда:

* ``onnx`` — ONNX Runtime (production-рантайм десктопа и Docker-образа);
* ``torch`` — PyTorch (полный режим, используется для обучения).

Результаты сохраняются в ``reports/latency_benchmark.json`` и
``reports/latency_benchmark.md`` (таблица для пояснительной записки).

Примеры::

    python benchmark.py                       # ONNX, 300 прогонов
    python benchmark.py --backend both        # ONNX + PyTorch
    python benchmark.py --check               # код выхода 1, если p99 > 100 мс
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_THRESHOLD_MS = 100.0


# ---------------------------------------------------------------------------
# загрузка моделей
# ---------------------------------------------------------------------------
def resolve_model_paths(
    service: str | None = "default",
    model: str | None = None,
    meta: str | None = None,
) -> tuple[Path, Path, str]:
    """Вернуть (model_path, meta_path, arch) для ONNX-модели."""
    if model:
        model_path = Path(model)
        if meta:
            meta_path = Path(meta)
        else:
            adjacent = model_path.with_name(model_path.stem + "_onnx.json")
            if not adjacent.exists():
                adjacent = model_path.with_name("model_onnx.json")
            meta_path = adjacent
        if not model_path.exists():
            raise FileNotFoundError(f"Модель не найдена: {model_path}")
        if not meta_path.exists():
            raise FileNotFoundError(f"Метаданные ONNX не найдены: {meta_path}")
    else:
        from src.services import service_paths

        paths = service_paths(BASE_DIR / "models", service or "default")
        model_path, meta_path = paths.onnx, paths.onnx_meta
        if not model_path.exists():
            raise FileNotFoundError(
                f"ONNX-модель сервиса {service!r} не найдена: {model_path}. "
                "Выполните python export_onnx.py --service default"
            )
    with open(meta_path, encoding="utf-8") as handle:
        meta_dict = json.load(handle)
    return model_path, meta_path, str(meta_dict.get("arch", "mlp"))


def load_onnx_bundle(model_path: Path, meta_path: Path) -> dict:
    """Загрузить ONNX-сессию и метаданные (без импорта Flask-приложения)."""
    import onnxruntime as ort

    with open(meta_path, encoding="utf-8") as handle:
        meta = json.load(handle)
    session = ort.InferenceSession(
        str(model_path), providers=["CPUExecutionProvider"]
    )
    meta["session"] = session
    meta["input_name"] = session.get_inputs()[0].name
    meta["mean"] = np.asarray(meta["mean"], dtype=np.float64)
    meta["scale"] = np.asarray(meta["scale"], dtype=np.float64)
    return meta


def load_torch_bundle(model_path: Path) -> dict:
    """Загрузить PyTorch-чекпоинт через общий загрузчик проекта."""
    from src.detect import load_model_bundle

    return load_model_bundle(model_path)


# ---------------------------------------------------------------------------
# измерения
# ---------------------------------------------------------------------------
def _make_input(
    arch: str, window: int, n_features: int, batch: int, seed: int
) -> np.ndarray:
    """Детерминированный батч стандартных значений (модель обучена на них)."""
    rng = np.random.default_rng(seed)
    values = rng.normal(0.0, 1.0, size=(batch, window, n_features))
    if arch == "mlp":
        values = values.reshape(batch, window * n_features)
    return np.ascontiguousarray(values.astype(np.float32))


def measure_onnx(
    bundle: dict,
    runs: int,
    warmup: int,
    batch: int,
    seed: int,
) -> list[float]:
    """Время session.run для одного батча, сек."""
    session = bundle["session"]
    input_name = bundle["input_name"]
    window = int(bundle["window"])
    n_features = len(bundle["features"])
    data = _make_input(str(bundle.get("arch", "mlp")), window, n_features, batch, seed)
    feed = {input_name: data}
    for _ in range(max(warmup, 0)):
        session.run(None, feed)
    samples: list[float] = []
    for _ in range(max(runs, 1)):
        started = time.perf_counter()
        session.run(None, feed)
        samples.append(time.perf_counter() - started)
    return samples


def measure_torch(
    bundle: dict,
    runs: int,
    warmup: int,
    batch: int,
    seed: int,
) -> list[float]:
    """Время прямого прохода модели для одного батча, сек."""
    import torch

    model = bundle["model"]
    model.eval()
    window = int(bundle["window"])
    n_features = len(bundle["features"])
    data = torch.from_numpy(
        _make_input(str(bundle.get("arch", "mlp")), window, n_features, batch, seed)
    )
    with torch.no_grad():
        for _ in range(max(warmup, 0)):
            model(data)
        samples: list[float] = []
        for _ in range(max(runs, 1)):
            started = time.perf_counter()
            model(data)
            samples.append(time.perf_counter() - started)
    return samples


def summarize(samples: list[float], batch: int, threshold_ms: float) -> dict:
    """Процентили и производительность по списку времён (сек)."""
    values = np.asarray(samples, dtype=np.float64) * 1000.0  # → мс
    if values.size == 0:
        raise ValueError("Пустой список замеров")
    mean_ms = float(values.mean())
    return {
        "runs": int(values.size),
        "batch": int(batch),
        "p50_ms": round(float(np.percentile(values, 50)), 4),
        "p95_ms": round(float(np.percentile(values, 95)), 4),
        "p99_ms": round(float(np.percentile(values, 99)), 4),
        "mean_ms": round(mean_ms, 4),
        "min_ms": round(float(values.min()), 4),
        "max_ms": round(float(values.max()), 4),
        "windows_per_sec": round(batch / (mean_ms / 1000.0), 1)
        if mean_ms > 0
        else None,
        "threshold_ms": float(threshold_ms),
        "passed": bool(float(np.percentile(values, 99)) <= threshold_ms),
    }


def _environment() -> dict:
    env = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": __import__("os").cpu_count(),
    }
    try:
        import onnxruntime

        env["onnxruntime"] = onnxruntime.__version__
    except Exception:  # pragma: no cover - onnxruntime обязателен, но не роняем отчёт
        env["onnxruntime"] = None
    try:
        import torch

        env["torch"] = torch.__version__
        env["torch_threads"] = torch.get_num_threads()
    except Exception:  # pragma: no cover
        env["torch"] = None
    return env


# ---------------------------------------------------------------------------
# запуск и отчёты
# ---------------------------------------------------------------------------
def run_benchmark(
    backend: str = "onnx",
    service: str | None = "default",
    model: str | None = None,
    meta: str | None = None,
    runs: int = 300,
    warmup: int = 30,
    batch: int = 1,
    threshold_ms: float = DEFAULT_THRESHOLD_MS,
    seed: int = 42,
) -> dict:
    """Выполнить замеры и вернуть структурированный результат."""
    backends: dict[str, dict] = {}
    model_path, meta_path, arch = resolve_model_paths(service, model, meta)

    if backend in ("onnx", "both", "auto"):
        try:
            bundle = load_onnx_bundle(model_path, meta_path)
        except ImportError:
            if backend == "onnx":
                raise
            bundle = None
        if bundle is not None:
            samples = measure_onnx(bundle, runs, warmup, batch, seed)
            backends["onnx"] = {
                "backend": "onnx",
                "arch": str(bundle.get("arch", arch)),
                "model": str(model_path),
                **summarize(samples, batch, threshold_ms),
            }

    if backend in ("torch", "both") or (backend == "auto" and not backends):
        checkpoint = model_path.with_name("model.pt")
        if not checkpoint.exists():
            checkpoint = BASE_DIR / "models" / "default" / "model.pt"
        bundle_t = load_torch_bundle(checkpoint)
        samples_t = measure_torch(bundle_t, runs, warmup, batch, seed)
        backends["torch"] = {
            "backend": "torch",
            "arch": str(bundle_t.get("arch", "mlp")),
            "model": str(checkpoint),
            **summarize(samples_t, batch, threshold_ms),
        }

    if not backends:
        raise RuntimeError("Не удалось выполнить ни один бэкенд бенчмарка")

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "window": int(
            json.loads(Path(meta_path).read_text(encoding="utf-8")).get("window", 30)
        ),
        "batch": int(batch),
        "runs": int(runs),
        "warmup": int(warmup),
        "threshold_ms": float(threshold_ms),
        "environment": _environment(),
        "backends": backends,
        "status": "PASS"
        if all(item["passed"] for item in backends.values())
        else "FAIL",
    }


def render_markdown(result: dict) -> str:
    """Markdown-отчёт с таблицей латентности."""
    lines = [
        "# Бенчмарк латентности инференса (NF-04)",
        "",
        f"Сгенерировано: {result['generated_at']}",
        "",
        "Критерий ТЗ: **p99 ≤ "
        f"{result['threshold_ms']:g} мс** (окно {result['window']} точек, CPU).",
        "",
        "## Окружение",
        "",
    ]
    env = result["environment"]
    for key in ("python", "platform", "machine", "cpu_count", "onnxruntime", "torch"):
        if env.get(key) is not None:
            lines.append(f"- {key}: `{env[key]}`")
    lines += [
        "",
        "## Результаты",
        "",
        "| Бэкенд | Архитектура | Окно | Батч | Прогонов | p50, мс | p95, мс | "
        "p99, мс | Среднее, мс | Окон/с | p99 ≤ 100 мс |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for item in result["backends"].values():
        lines.append(
            "| {backend} | {arch} | {window} | {batch} | {runs} | {p50} | {p95} | "
            "{p99} | {mean} | {wps} | {status} |".format(
                backend=item["backend"],
                arch=item["arch"],
                window=result["window"],
                batch=item["batch"],
                runs=item["runs"],
                p50=f"{item['p50_ms']:.3f}",
                p95=f"{item['p95_ms']:.3f}",
                p99=f"{item['p99_ms']:.3f}",
                mean=f"{item['mean_ms']:.3f}",
                wps=item["windows_per_sec"],
                status="✅" if item["passed"] else "❌",
            )
        )
    lines += [
        "",
        "## Вывод",
        "",
        (
            "Критерий выполнен: p99 инференса не превышает "
            f"{result['threshold_ms']:g} мс на CPU."
            if result["status"] == "PASS"
            else "Критерий НЕ выполнен: p99 превышает "
            f"{result['threshold_ms']:g} мс."
        ),
        "",
        "> Время измеряется вокруг одного прямого прохода модели "
        "(ONNX Runtime `session.run` / PyTorch `model(...)`), без "
        "предобработки и ввода-вывода.",
        "",
    ]
    return "\n".join(lines)


def save_reports(result: dict, out_prefix: str | Path) -> tuple[Path, Path]:
    """Сохранить JSON и Markdown-отчёты."""
    prefix = Path(out_prefix)
    prefix.parent.mkdir(parents=True, exist_ok=True)
    json_path = prefix.with_suffix(".json")
    md_path = prefix.with_suffix(".md")
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md_path.write_text(render_markdown(result), encoding="utf-8")
    return json_path, md_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Бенчмарк латентности инференса")
    parser.add_argument("--backend", default="onnx", choices=["auto", "onnx", "torch", "both"])
    parser.add_argument("--service", default="default", help="сервис для models/{service}/")
    parser.add_argument("--model", default=None, help="путь к ONNX-модели")
    parser.add_argument("--meta", default=None, help="путь к метаданным ONNX")
    parser.add_argument("--runs", type=int, default=300, help="число замеров")
    parser.add_argument("--warmup", type=int, default=30, help="прогревочных прогонов")
    parser.add_argument("--batch", type=int, default=1, help="размер батча")
    parser.add_argument("--threshold-ms", type=float, default=DEFAULT_THRESHOLD_MS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out", default=str(BASE_DIR / "reports" / "latency_benchmark"),
        help="префикс файлов отчёта (без расширения)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="код выхода 1, если p99 превышает порог",
    )
    args = parser.parse_args(argv)

    result = run_benchmark(
        backend=args.backend,
        service=args.service,
        model=args.model,
        meta=args.meta,
        runs=args.runs,
        warmup=args.warmup,
        batch=args.batch,
        threshold_ms=args.threshold_ms,
        seed=args.seed,
    )
    json_path, md_path = save_reports(result, args.out)
    print(render_markdown(result))
    print(f"JSON: {json_path}\nMarkdown: {md_path}")
    if args.check and result["status"] != "PASS":
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
