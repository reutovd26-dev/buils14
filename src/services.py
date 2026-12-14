"""Реестр сервис-специфичных моделей (F-MSV-01).

Мультисервисная архитектура хранит отдельную модель на каждый сервис:

    models/
        default/                 # fallback-модель (F-MSV-02)
            model.pt             # PyTorch-чекпоинт
            model_meta.json      # метаданные чекпоинта
            model.onnx           # ONNX для лёгкого режима
            model_onnx.json      # метаданные ONNX
        checkout/
            model.pt ...
        payments/
            model.onnx ...
        history/                 # история версий (F-RET-05), не сервис

Модуль — чистый слой хранения: пути, проверка имён, перечисление сервисов.
Он не зависит от PyTorch/Flask и используется CLI обучения (F-MSV-05),
REST API (F-MSV-03) и селектором сервиса в дашборде (F-MSV-04).
"""
from __future__ import annotations

import re
import shutil
from dataclasses import dataclass
from pathlib import Path

DEFAULT_SERVICE = "default"

# Имя сервиса = имя каталога: безопасное для файловой системы, без путей.
_SERVICE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

# Каталоги внутри models/, которые не являются сервисами.
RESERVED_DIRS = frozenset({"history"})

CHECKPOINT_NAME = "model.pt"
ONNX_NAME = "model.onnx"
ONNX_META_NAME = "model_onnx.json"


def normalize_service(name: str | None) -> str:
    """Нормализует имя сервиса; пустое/None → ``default``.

    Бросает ``ValueError`` на именах, опасных для файловой системы
    (разделители путей, ``..``, скрытые каталоги, зарезервированные имена),
    чтобы параметр ``service`` из API не мог выйти за пределы models/.
    """
    if name is None:
        return DEFAULT_SERVICE
    value = str(name).strip()
    if not value:
        return DEFAULT_SERVICE
    if value.lower() in RESERVED_DIRS:
        raise ValueError(f"Имя сервиса зарезервировано: {value!r}")
    if not _SERVICE_RE.match(value):
        raise ValueError(
            f"Недопустимое имя сервиса {value!r}: разрешены буквы, цифры, "
            " '_', '-', '.' (до 64 символов, без разделителей путей)"
        )
    return value


@dataclass(frozen=True)
class ServicePaths:
    """Пути файлов модели одного сервиса внутри models/{service}/."""

    service: str
    dir: Path
    checkpoint: Path
    checkpoint_meta: Path
    onnx: Path
    onnx_meta: Path

    @property
    def has_checkpoint(self) -> bool:
        return self.checkpoint.exists()

    @property
    def has_onnx(self) -> bool:
        return self.onnx.exists()

    def exists(self) -> bool:
        """Есть ли у сервиса хотя бы одна модель (ONNX или PyTorch)."""
        return self.has_checkpoint or self.has_onnx

    def as_dict(self) -> dict:
        return {
            "service": self.service,
            "dir": str(self.dir),
            "has_checkpoint": self.has_checkpoint,
            "has_onnx": self.has_onnx,
        }


def service_paths(model_dir: str | Path, service: str | None) -> ServicePaths:
    """Пути модели сервиса: ``models/{service}/model.onnx`` и сопутствующие файлы."""
    name = normalize_service(service)
    directory = Path(model_dir) / name
    checkpoint = directory / CHECKPOINT_NAME
    return ServicePaths(
        service=name,
        dir=directory,
        checkpoint=checkpoint,
        checkpoint_meta=checkpoint.with_name(checkpoint.stem + "_meta.json"),
        onnx=directory / ONNX_NAME,
        onnx_meta=directory / ONNX_META_NAME,
    )


def ensure_service_dir(model_dir: str | Path, service: str | None) -> ServicePaths:
    """Создаёт каталог сервиса (если нужно) и возвращает его пути."""
    paths = service_paths(model_dir, service)
    paths.dir.mkdir(parents=True, exist_ok=True)
    return paths


def has_service_model(model_dir: str | Path, service: str | None) -> bool:
    """Есть ли у сервиса собственная модель (ONNX или чекпоинт)."""
    return service_paths(model_dir, service).exists()


def list_services(model_dir: str | Path) -> list[dict]:
    """Сервисы с моделями: ``default`` первым, остальные по алфавиту.

    Каталоги без моделей и зарезервированные (``history``) не попадают
    в список. Возвращает словари ``ServicePaths.as_dict()``.
    """
    root = Path(model_dir)
    if not root.is_dir():
        return []
    found: list[ServicePaths] = []
    for child in sorted(root.iterdir()):
        if not child.is_dir() or child.name in RESERVED_DIRS or child.name.startswith("."):
            continue
        try:
            name = normalize_service(child.name)
        except ValueError:
            continue
        paths = service_paths(root, name)
        if paths.exists():
            found.append(paths)
    found.sort(key=lambda p: (p.service != DEFAULT_SERVICE, p.service))
    return [paths.as_dict() for paths in found]


# ---------------------------------------------------------------------------
# Fallback-модель models/default/ (F-MSV-02)
# ---------------------------------------------------------------------------

MODEL_KINDS = ("onnx", "checkpoint")


def _legacy_paths(model_dir: str | Path) -> ServicePaths:
    """Совместимость со старой раскладкой: модели прямо в корне models/."""
    root = Path(model_dir)
    checkpoint = root / CHECKPOINT_NAME
    return ServicePaths(
        service=DEFAULT_SERVICE,
        dir=root,
        checkpoint=checkpoint,
        checkpoint_meta=checkpoint.with_name(checkpoint.stem + "_meta.json"),
        onnx=root / ONNX_NAME,
        onnx_meta=root / ONNX_META_NAME,
    )


@dataclass(frozen=True)
class ResolvedModel:
    """Результат разрешения модели для сервиса.

    ``requested`` — запрошенный сервис, ``service`` — сервис, чья модель
    реально выбрана (при fallback — ``default``). ``legacy=True`` означает
    старую раскладку с файлами в корне models/ (без каталога default/).
    """

    requested: str
    service: str
    kind: str
    paths: ServicePaths
    fallback: bool
    legacy: bool = False

    @property
    def path(self) -> Path:
        return self.paths.onnx if self.kind == "onnx" else self.paths.checkpoint

    @property
    def meta_path(self) -> Path:
        return self.paths.onnx_meta if self.kind == "onnx" else self.paths.checkpoint_meta

    def as_dict(self) -> dict:
        return {
            "requested": self.requested,
            "service": self.service,
            "kind": self.kind,
            "fallback": self.fallback,
            "legacy": self.legacy,
            "path": str(self.path),
            "meta_path": str(self.meta_path),
        }


def resolve_model(
    model_dir: str | Path,
    service: str | None = None,
    kind: str = "onnx",
) -> ResolvedModel | None:
    """Выбрать модель сервиса с fallback на ``models/default/`` (F-MSV-02).

    Порядок поиска для ``kind`` (``onnx`` или ``checkpoint``):

    1. ``models/{service}/model.onnx`` (или ``model.pt``) — своя модель;
    2. ``models/default/model.onnx`` — fallback-модель, если своей нет;
    3. файлы в корне ``models/`` — старая раскладка до мультисервисности.

    Возвращает ``None``, если подходящей модели нет нигде. Имя сервиса
    проходит ту же валидацию, что и в ``service_paths`` (защита от выхода
    за пределы models/).
    """
    if kind not in MODEL_KINDS:
        raise ValueError(f"kind должен быть одним из {MODEL_KINDS}, получено {kind!r}")
    name = normalize_service(service)
    root = Path(model_dir)
    candidates = [name] if name == DEFAULT_SERVICE else [name, DEFAULT_SERVICE]
    for candidate in candidates:
        paths = service_paths(root, candidate)
        target = paths.onnx if kind == "onnx" else paths.checkpoint
        if target.exists():
            return ResolvedModel(
                requested=name,
                service=candidate,
                kind=kind,
                paths=paths,
                fallback=candidate != name,
            )
    legacy = _legacy_paths(root)
    target = legacy.onnx if kind == "onnx" else legacy.checkpoint
    if target.exists():
        return ResolvedModel(
            requested=name,
            service=DEFAULT_SERVICE,
            kind=kind,
            paths=legacy,
            fallback=name != DEFAULT_SERVICE,
            legacy=True,
        )
    return None


def ensure_default_model(
    model_dir: str | Path, refresh: bool = False
) -> ServicePaths:
    """Гарантирует наличие fallback-модели в ``models/default/`` (F-MSV-02).

    Идемпотентная миграция старой раскладки: файлы ``models/model.pt``,
    ``model_meta.json``, ``model.onnx``, ``model_onnx.json`` копируются в
    ``models/default/``, если их там ещё нет (существующие не трогаются).
    С ``refresh=True`` дополнительно обновляет файлы default-каталога,
    если корневые версии новее (mtime) — так fallback остаётся актуальным
    после переобучения, которое пишет в корень models/.

    Ошибки файловой системы (например, read-only бандл PyInstaller) не
    пробрасываются: старая раскладка продолжит работать через resolve_model.
    """
    root = Path(model_dir)
    paths = service_paths(root, DEFAULT_SERVICE)
    if not root.is_dir():
        return paths
    legacy = _legacy_paths(root)
    pairs = (
        (legacy.checkpoint, paths.checkpoint),
        (legacy.checkpoint_meta, paths.checkpoint_meta),
        (legacy.onnx, paths.onnx),
        (legacy.onnx_meta, paths.onnx_meta),
    )
    try:
        pending: list[tuple[Path, Path]] = []
        for src, dst in pairs:
            if not src.exists():
                continue
            if not dst.exists():
                pending.append((src, dst))
            elif refresh and src.stat().st_mtime > dst.stat().st_mtime:
                pending.append((src, dst))
        if not pending:
            return paths
        paths.dir.mkdir(parents=True, exist_ok=True)
        for src, dst in pending:
            shutil.copy2(src, dst)
    except OSError:
        pass
    return paths
