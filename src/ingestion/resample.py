"""Ресемплинг телеметрии к минутному разрешению и обработка пропусков (F-ING-04).

Источники отдают точки с разным шагом (15 с, 30 с, 2 мин) и с пропусками
из-за перезапуска экспортёров. Модель ожидает равномерный ряд с шагом
1 минута, поэтому все данные перед выгрузкой в CSV проходят через
:func:`resample_to_minute`.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable

import pandas as pd

from .mapping import INTERNAL_FEATURES

GAP_METHODS = ("interpolate", "ffill", "zero")


@dataclass
class ResampleReport:
    """Сводка о качестве ресемплинга для журнала и страницы источников."""

    freq: str = "1min"
    method: str = "interpolate"
    gap_limit: int = 5
    rows_in: int = 0
    rows_out: int = 0
    duplicates: int = 0
    missing_cells: int = 0
    filled_cells: int = 0
    remaining_cells: int = 0
    gap_runs: int = 0
    largest_gap_minutes: float = 0.0
    missing_columns: list[str] = field(default_factory=list)
    filled_missing_columns: list[str] = field(default_factory=list)
    services: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _gap_stats(timestamps: pd.Series, freq: str) -> tuple[int, float]:
    if len(timestamps) < 2:
        return 0, 0.0
    diffs = timestamps.sort_values().diff().dropna()
    step = pd.Timedelta(freq)
    gaps = diffs[diffs > step]
    if gaps.empty:
        return 0, 0.0
    largest = float(gaps.max() / pd.Timedelta(minutes=1))
    return int(len(gaps)), largest


def _fill_series(
    series: pd.Series, method: str, gap_limit: int
) -> tuple[pd.Series, int]:
    """Заполняет пропуски, возвращает ряд и число незаполненных ячеек."""
    if method == "zero":
        return series.fillna(0.0), 0
    if method == "ffill":
        filled = series.ffill(limit=gap_limit)
        filled = filled.bfill(limit=gap_limit)
        filled = filled.ffill().bfill()
        return filled, int(filled.isna().sum())
    # interpolate: линейная интерполяция по времени с ограничением длины
    filled = series.interpolate(method="time", limit=gap_limit, limit_area="inside")
    filled = filled.ffill(limit=gap_limit).bfill(limit=gap_limit)
    if filled.isna().any():
        # Края ряда и очень длинные пропуски: заполняем медианой, чтобы
        # модель получила числовой ряд; факт фиксируется в отчёте.
        median = float(series.median()) if series.notna().any() else 0.0
        filled = filled.fillna(median)
    return filled, int(filled.isna().sum())


def _resample_single(
    frame: pd.DataFrame,
    freq: str,
    method: str,
    gap_limit: int,
    features: Iterable[str],
) -> tuple[pd.DataFrame, ResampleReport]:
    features = list(features)
    report = ResampleReport(freq=freq, method=method, gap_limit=gap_limit)

    data = frame.copy()
    data["timestamp"] = pd.to_datetime(data["timestamp"], errors="coerce")
    data = data.dropna(subset=["timestamp"]).sort_values("timestamp")
    if data.empty:
        return pd.DataFrame(columns=["timestamp", *features]), report

    report.rows_in = int(len(data))
    report.duplicates = int(data["timestamp"].duplicated().sum())

    for name in features:
        if name not in data.columns:
            data[name] = float("nan")
            report.missing_columns.append(name)

    indexed = data.set_index("timestamp")
    numeric = indexed[features].apply(pd.to_numeric, errors="coerce")
    resampled = numeric.resample(freq).mean()
    full_index = pd.date_range(resampled.index.min(), resampled.index.max(), freq=freq)
    resampled = resampled.reindex(full_index)
    resampled.index.name = "timestamp"

    report.rows_out = int(len(resampled))
    report.missing_cells = int(resampled.isna().sum().sum())

    gap_runs, largest_gap = _gap_stats(indexed.index.to_series(), freq)
    report.gap_runs = gap_runs
    report.largest_gap_minutes = largest_gap

    for name in features:
        series = resampled[name]
        if series.isna().all():
            # Метрики нет в источнике — оставляем NaN, чтобы это было видно
            # в отчёте, но не подменяем данные нулями молча.
            continue
        filled, remaining = _fill_series(series, method, gap_limit)
        report.remaining_cells += remaining
        resampled[name] = filled

    report.filled_cells = report.missing_cells - int(
        resampled.isna().sum().sum()
    )
    # Полностью отсутствующие признаки не подменяются: ingest.py сообщит
    # о них пользователю, чтобы источник можно было донастроить.
    report.filled_missing_columns = []

    result = resampled.reset_index()
    if "service" in frame.columns and frame["service"].notna().any():
        service = str(frame["service"].dropna().iloc[0])
        result["service"] = service
        report.services = [service]
    return result, report


def resample_to_minute(
    frame: pd.DataFrame,
    freq: str = "1min",
    method: str = "interpolate",
    gap_limit: int = 5,
    features: Iterable[str] | None = None,
) -> tuple[pd.DataFrame, ResampleReport]:
    """Приводит телеметрию к равномерной минутной сетке.

    * дубликаты отметок времени усредняются (``resample().mean()``);
    * пропуски короче ``gap_limit`` минут интерполируются (или заполняются
      вперёд при ``method="ffill"``);
    * длинные пропуски и края ряда заполняются медианой, а их количество
      попадает в отчёт;
    * отсутствующие в источнике признаки остаются ``NaN`` и перечисляются
      в ``report.missing_columns``.

    Возвращает ``(dataframe, report)``.
    """
    if method not in GAP_METHODS:
        raise ValueError(f"Неизвестный метод заполнения {method!r}: {GAP_METHODS}")
    features = list(features or INTERNAL_FEATURES)
    if "timestamp" not in frame.columns:
        raise ValueError("В таблице нет столбца timestamp")

    if "service" in frame.columns and frame["service"].nunique(dropna=True) > 1:
        parts: list[pd.DataFrame] = []
        reports: list[ResampleReport] = []
        for service, part in frame.groupby("service", dropna=False):
            part = part.copy()
            part["service"] = str(service)
            resampled, report = _resample_single(part, freq, method, gap_limit, features)
            parts.append(resampled)
            reports.append(report)
        combined = pd.concat(parts, ignore_index=True).sort_values(
            ["timestamp", "service"]
        )
        total = ResampleReport(
            freq=freq,
            method=method,
            gap_limit=gap_limit,
            rows_in=sum(item.rows_in for item in reports),
            rows_out=sum(item.rows_out for item in reports),
            duplicates=sum(item.duplicates for item in reports),
            missing_cells=sum(item.missing_cells for item in reports),
            filled_cells=sum(item.filled_cells for item in reports),
            remaining_cells=sum(item.remaining_cells for item in reports),
            gap_runs=sum(item.gap_runs for item in reports),
            largest_gap_minutes=max(
                (item.largest_gap_minutes for item in reports), default=0.0
            ),
            missing_columns=sorted({col for item in reports for col in item.missing_columns}),
            filled_missing_columns=sorted(
                {col for item in reports for col in item.filled_missing_columns}
            ),
            services=sorted(str(name) for name in frame["service"].dropna().unique()),
        )
        return combined.reset_index(drop=True), total

    return _resample_single(frame, freq, method, gap_limit, features)
