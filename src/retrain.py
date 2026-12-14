"""Автоматическое переобучение модели при дрейфе данных (F-RET-01..05).

Модуль реализует замкнутый цикл адаптации модели:

1. ``build_retrain_sample`` формирует обучающую выборку из последних N дней
   и передаёт в обучение только нормальные окна (окна, содержащие аномалии,
   отбрасываются — та же политика, что и при первичном обучении).
2. Новая модель обучается с ранней остановкой; параллельно считается F1
   старой и новой моделей на единой holdout-выборке.
3. Чекпоинт заменяется атомарно (``os.replace``) только при улучшении F1
   не менее чем на заданный порог (по умолчанию 1 % относительно старой
   модели). Если улучшения нет — рабочая модель не трогается.
4. После успешной замены модель автоматически экспортируется в ONNX.
5. Каждая заменённая версия сохраняется в ``models/history/`` с метаданными
   (F1 до/после, размер выборки, архитектура, время).

Запуск из командной строки: ``python retrain.py --days 7``.
REST API и GUI находятся в ``web/app.py`` (F-RET-06, F-RET-07).
"""
from __future__ import annotations

import copy
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from config import Config
from .checkpoint import save_checkpoint
from .data import ALL_FEATURES, add_time_features
from .detect import compute_scores_with_features, load_model_bundle
from .metrics import classification_metrics
from .train import train

ProgressCallback = Callable[..., None]


@dataclass
class RetrainConfig:
    """Параметры автоматического переобучения."""

    days: int = 7                       # окно данных для обучения (F-RET-01)
    holdout_frac: float = 0.2           # доля выборки под контрольную оценку
    min_f1_improvement: float = 0.01    # минимальный относительный прирост F1 (F-RET-03)
    min_rows: int = 500                 # минимум строк в выборке
    model_path: Path | None = None      # рабочая модель (по умолчанию models/model.pt)
    history_dir: Path | None = None     # каталог истории версий (F-RET-05)
    onnx_path: Path | None = None       # ONNX-модель для десктоп-приложения
    onnx_meta_path: Path | None = None  # метаданные ONNX


def build_retrain_sample(
    df: pd.DataFrame,
    days: int = 7,
    min_rows: int | None = None,
) -> pd.DataFrame:
    """Возвращает данные за последние ``days`` дней (F-RET-01).

    Аномальные строки не выбрасываются из ряда: это разорвало бы скользящие
    окна. Вместо этого фильтрация выполняется на уровне окон при обучении —
    ``src.train.train`` использует только окна без единой аномальной точки.
    """
    if "timestamp" not in df.columns:
        raise ValueError("В данных нет столбца timestamp")
    frame = df.copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp")
    if frame.empty:
        raise ValueError("Нет данных с корректными временными метками")
    if days <= 0:
        raise ValueError("days должен быть положительным")

    end = frame["timestamp"].max()
    start = end - pd.Timedelta(days=float(days))
    sample = frame[frame["timestamp"] >= start].reset_index(drop=True)
    if min_rows is not None and len(sample) < min_rows:
        raise ValueError(
            f"Недостаточно данных для переобучения: {len(sample)} строк "
            f"(нужно не менее {min_rows})"
        )
    return sample


def anomaly_stats(sample: pd.DataFrame) -> dict:
    """Количество аномальных строк в выборке (для отчёта)."""
    if "is_anomaly" not in sample.columns:
        return {"rows": int(len(sample)), "anomaly_rows": 0}
    labels = pd.to_numeric(sample["is_anomaly"], errors="coerce").fillna(0)
    return {
        "rows": int(len(sample)),
        "anomaly_rows": int((labels.astype(int) == 1).sum()),
    }


def evaluate_model_on_holdout(
    bundle: dict,
    holdout: pd.DataFrame,
    val_fraction: float = 0.5,
) -> dict:
    """Считает F1 модели на holdout-выборке.

    Порог подбирается отдельно для каждой модели как оптимальный по F1 на
    самой holdout-выборке (oracle-порог). Это делает сравнение честным:
    обе модели оцениваются в равных условиях, без влияния случайного
    распределения аномалий между валидационной и тестовой половинами.
    """
    del val_fraction  # параметр оставлен для обратной совместимости API
    if "score" not in holdout.columns:
        frame = add_time_features(holdout) if any(
            column not in holdout.columns for column in ALL_FEATURES
        ) else holdout.copy()
        scores, _ = compute_scores_with_features(frame, bundle)
        frame["score"] = scores
    else:
        frame = holdout.copy()
        frame["score"] = pd.to_numeric(frame["score"], errors="coerce")

    frame = frame.dropna(subset=["score"]).reset_index(drop=True)
    if len(frame) < 4:
        return {
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "threshold": None,
            "test_points": int(len(frame)),
            "reason": "Недостаточно точек для оценки",
        }

    labels = pd.to_numeric(
        frame.get("is_anomaly", pd.Series(0, index=frame.index)), errors="coerce"
    ).fillna(0).astype(int).to_numpy()
    scores = frame["score"].to_numpy(dtype=np.float64)

    candidates = np.unique(np.quantile(scores, np.linspace(0.5, 0.9999, 600)))
    best_f1, best_threshold = 0.0, float(candidates[-1])
    for threshold in candidates:
        pred = scores >= threshold
        tp = int((pred & (labels == 1)).sum())
        fp = int((pred & (labels == 0)).sum())
        fn = int((~pred & (labels == 1)).sum())
        denom = 2 * tp + fp + fn
        f1 = (2 * tp / denom) if denom else 0.0
        if f1 > best_f1:
            best_f1, best_threshold = f1, float(threshold)

    pred = (scores >= best_threshold).astype(int)
    metrics = classification_metrics(labels, pred, scores)
    return {
        "f1": float(metrics["f1"]),
        "precision": float(metrics["precision"]),
        "recall": float(metrics["recall"]),
        "threshold": float(best_threshold),
        "threshold_method": "best_f1",
        "test_points": int(len(frame)),
    }


def _is_improvement(old_f1: float, new_f1: float, min_relative: float) -> bool:
    """True, если новая модель лучше старой минимум на ``min_relative``."""
    if new_f1 <= old_f1:
        return False
    if old_f1 <= 0.0:
        return True
    return (new_f1 - old_f1) / old_f1 >= min_relative


def _atomic_replace(src: Path, dst: Path) -> None:
    """Копирует файл во временную пару и атомарно подменяет ``os.replace``."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def _history_bundle(info: dict, cfg: Config) -> dict:
    """Собирает чекпоинт для истории из результата train()."""
    model = info["model"]
    return {
        "state_dict": {key: value.cpu() for key, value in model.state_dict().items()},
        "arch": cfg.arch,
        "window": int(cfg.window),
        "latent_dim": int(cfg.latent_dim),
        "hidden_dims": list(cfg.hidden_dims),
        "dropout": float(cfg.dropout),
        "features": list(ALL_FEATURES),
        "scaler": info["scaler"].to_dict(),
        "train_config": cfg.as_dict(),
        "best_val_loss": float(info.get("best_val_loss", float("nan"))),
    }


def _save_history(
    bundle: dict,
    cfg: Config,
    history_dir: Path,
    report: dict,
) -> dict:
    """Сохраняет версию модели в models/history/ с метаданными (F-RET-05)."""
    history_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = history_dir / f"model_{stamp}.pt"
    save_checkpoint(bundle, target)

    meta_path = target.with_name(target.stem + "_meta.json")
    meta: dict = {}
    if meta_path.exists():
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            meta = {}
    meta.update(
        {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "retrain_version": 1,
            "days": report["sample"]["days"],
            "train_rows": report["sample"]["train_rows"],
            "holdout_rows": report["sample"]["holdout_rows"],
            "f1_old": report["old_model"]["f1"],
            "f1_new": report["new_model"]["f1"],
            "f1_gain": report["f1_gain"],
            "improved": True,
        }
    )
    meta_path.write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return {
        "checkpoint": str(target),
        "meta": str(meta_path),
        "created_at": meta["created_at"],
    }


def run_retrain(
    cfg: Config,
    df: pd.DataFrame,
    settings: RetrainConfig | None = None,
    progress: ProgressCallback | None = None,
) -> dict:
    """Полный цикл переобучения (F-RET-01..05).

    Возвращает отчёт: метрики старой/новой модели, флаг замены, путь к
    истории версий и потерю по эпохам. Никогда не меняет рабочую модель,
    если улучшение F1 ниже порога.
    """
    settings = settings or RetrainConfig()
    model_path = Path(settings.model_path or cfg.model_dir / "model.pt")
    # Артефакты по умолчанию лежат рядом с моделью, а не в cfg.model_dir:
    # так переобучение в временном каталоге не затрагивает рабочий models/.
    history_dir = Path(settings.history_dir or model_path.parent / "history")
    onnx_path = Path(settings.onnx_path or model_path.parent / "model.onnx")
    onnx_meta = Path(
        settings.onnx_meta_path or model_path.parent / "model_onnx.json"
    )

    def emit(stage: str, fraction: float, message: str, extra: dict | None = None) -> None:
        if progress is not None:
            try:
                progress(stage, float(fraction), message, extra or {})
            except Exception:  # noqa: BLE001 - прогресс не должен ронять обучение
                pass

    emit("sample", 0.02, f"Формирую выборку за последние {settings.days} дн.")
    sample = build_retrain_sample(df, settings.days, settings.min_rows)
    stats = anomaly_stats(sample)

    split_at = max(1, int(round(len(sample) * (1.0 - settings.holdout_frac))))
    train_part = sample.iloc[:split_at]
    holdout = sample.iloc[split_at:]
    if len(holdout) < max(cfg.window * 2, 10):
        raise ValueError(
            "Слишком мало данных для контрольной выборки: "
            f"{len(holdout)} строк (окно модели {cfg.window})"
        )
    emit(
        "sample",
        0.08,
        f"Выборка: {len(train_part)} train / {len(holdout)} holdout, "
        f"аномальных строк: {stats['anomaly_rows']}",
    )

    # --- оценка старой модели (F-RET-02) -----------------------------------
    old_metrics: dict = {"f1": 0.0, "reason": "Модель отсутствует"}
    if model_path.exists():
        try:
            old_bundle = load_model_bundle(model_path)
            old_metrics = evaluate_model_on_holdout(old_bundle, holdout)
        except Exception as exc:  # noqa: BLE001 - старая модель не должна блокировать
            old_metrics = {"f1": 0.0, "reason": f"Ошибка оценки: {exc}"}
    old_f1 = float(old_metrics.get("f1", 0.0))
    emit("evaluate", 0.15, f"F1 старой модели на holdout: {old_f1:.4f}")

    # --- обучение новой модели (F-RET-02) ----------------------------------
    loss_history: list[dict] = []
    with tempfile.TemporaryDirectory(prefix="retrain_") as tmp:
        tmpdir = Path(tmp)
        train_cfg = copy.deepcopy(cfg)
        train_cfg.report_dir = tmpdir / "reports"
        train_cfg.model_dir = tmpdir / "models"
        train_cfg.ensure_dirs()

        def on_epoch(epoch: int, train_loss: float, val_loss: float) -> None:
            loss_history.append(
                {
                    "epoch": int(epoch),
                    "train_loss": float(train_loss),
                    "val_loss": float(val_loss),
                }
            )
            fraction = 0.2 + 0.55 * (epoch / max(train_cfg.epochs, 1))
            emit(
                "train",
                fraction,
                f"Эпоха {epoch}: train {train_loss:.5f}, val {val_loss:.5f}",
                {"loss_history": list(loss_history)},
            )

        candidate_path = tmpdir / "model_candidate.pt"
        info = train(
            train_cfg,
            train_part,
            verbose=False,
            model_path=candidate_path,
            epoch_callback=on_epoch,
        )

        new_bundle = {
            "model": info["model"],
            "scaler": info["scaler"],
            "arch": train_cfg.arch,
            "window": int(train_cfg.window),
            "latent_dim": int(train_cfg.latent_dim),
            "hidden_dims": list(train_cfg.hidden_dims),
            "dropout": float(train_cfg.dropout),
        }

        emit("evaluate", 0.78, "Оцениваю новую модель на holdout")
        new_metrics = evaluate_model_on_holdout(new_bundle, holdout)
        new_f1 = float(new_metrics.get("f1", 0.0))
        improved = _is_improvement(old_f1, new_f1, settings.min_f1_improvement)
        gain = new_f1 - old_f1

        report: dict = {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "days": settings.days,
            "model_path": str(model_path),
            "sample": {
                "days": settings.days,
                "rows": int(len(sample)),
                "anomaly_rows": stats["anomaly_rows"],
                "train_rows": int(len(train_part)),
                "holdout_rows": int(len(holdout)),
            },
            "old_model": old_metrics,
            "new_model": new_metrics,
            "f1_old": old_f1,
            "f1_new": new_f1,
            "f1_gain": float(gain),
            "min_f1_improvement": float(settings.min_f1_improvement),
            "improved": bool(improved),
            "replaced": False,
            "history": None,
            "onnx_exported": False,
            "loss_history": loss_history,
            "best_val_loss": float(info.get("best_val_loss", float("nan"))),
            "epochs_trained": int(info.get("epochs_trained", len(loss_history))),
        }

        if not improved:
            emit(
                "done",
                1.0,
                "Улучшение ниже порога — рабочая модель не изменена.",
            )
            _write_report(cfg, report)
            return report

        # --- атомарная замена чекпоинта (F-RET-03) -------------------------
        emit("replace", 0.9, "Улучшение подтверждено: заменяю чекпоинт")
        _atomic_replace(candidate_path, model_path)
        candidate_meta = candidate_path.with_name(candidate_path.stem + "_meta.json")
        if candidate_meta.exists():
            _atomic_replace(
                candidate_meta,
                model_path.with_name(model_path.stem + "_meta.json"),
            )
        report["replaced"] = True

        # --- экспорт в ONNX (F-RET-04) ------------------------------------
        try:
            from export_onnx import export_onnx

            tmp_onnx = tmpdir / "model.onnx"
            tmp_meta = tmpdir / "model_onnx.json"
            export_onnx(new_bundle, tmp_onnx, tmp_meta)
            _atomic_replace(tmp_onnx, onnx_path)
            _atomic_replace(tmp_meta, onnx_meta)
            report["onnx_exported"] = True
            emit("export", 0.95, f"ONNX экспортирован: {onnx_path.name}")
        except Exception as exc:  # noqa: BLE001 - экспорт не должен ронять замену
            report["onnx_error"] = str(exc)
            emit("export", 0.95, f"ONNX-экспорт не выполнен: {exc}")

        # --- история версий (F-RET-05) ------------------------------------
        try:
            bundle = _history_bundle(info, train_cfg)
            report["history"] = _save_history(
                bundle, train_cfg, history_dir, report
            )
            emit("history", 0.98, f"Версия сохранена в {history_dir}")
        except Exception as exc:  # noqa: BLE001
            report["history_error"] = str(exc)

        emit("done", 1.0, "Переобучение завершено, модель обновлена.")
        _write_report(cfg, report)
        return report


def _write_report(cfg: Config, report: dict) -> None:
    """Сохраняет отчёт о последнем переобучении в reports/retrain_report.json."""
    try:
        cfg.report_dir.mkdir(parents=True, exist_ok=True)
        path = cfg.report_dir / "retrain_report.json"
        path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
    except OSError:
        pass


def load_history(history_dir: str | Path) -> list[dict]:
    """Возвращает список версий моделей из ``models/history/``."""
    directory = Path(history_dir)
    if not directory.exists():
        return []
    versions: list[dict] = []
    for meta_path in sorted(directory.glob("model_*_meta.json")):
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        meta["meta_path"] = str(meta_path)
        meta["checkpoint"] = str(
            meta_path.with_name(meta_path.name.replace("_meta.json", ".pt"))
        )
        versions.append(meta)
    return versions
