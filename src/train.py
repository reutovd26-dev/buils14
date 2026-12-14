"""Обучение автоэнкодера на нормальной телеметрии."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from config import Config
from .data import (
    ALL_FEATURES,
    WindowScaler,
    add_time_features,
    build_windows,
    split_time,
    window_labels,
)
from .model import build_model, count_parameters


def _to_tensor(X: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))


def train(
    cfg: Config,
    df: pd.DataFrame,
    verbose: bool = True,
    model_path: str | Path | None = None,
    epoch_callback: "Callable[[int, float, float], None] | None" = None,
) -> dict:
    """Обучает модель и сохраняет чекпоинт.

    По умолчанию чекпоинт пишется в ``cfg.model_dir / 'model.pt'``; аргумент
    ``model_path`` позволяет сохранить модель в произвольный файл (например,
    при экспериментах с несколькими архитектурами).

    Возвращает словарь с историей обучения, скейлером и метриками.
    """
    model_path = Path(model_path) if model_path is not None else cfg.model_dir / "model.pt"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    cfg.ensure_dirs()
    if any(column not in df.columns for column in ALL_FEATURES):
        df = add_time_features(df)
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = split_time(df, cfg.train_frac, cfg.val_frac)
    train_df = df[df["split"] == "train"]

    values = train_df[ALL_FEATURES].to_numpy(dtype=np.float64)
    labels = train_df["is_anomaly"].to_numpy(dtype=np.int64)
    X = build_windows(values, cfg.window, cfg.stride)
    y = window_labels(labels, cfg.window, cfg.stride)
    X = X[y.max(axis=1) == 0]  # обучаемся только на полностью нормальных окнах
    if len(X) < 100:
        raise ValueError(
            "Слишком мало нормальных окон для обучения. Увеличьте объём данных."
        )

    n_val = max(1, int(len(X) * cfg.val_fraction))
    X_train, X_val = X[:-n_val], X[-n_val:]

    scaler = WindowScaler().fit(X_train)
    X_train = scaler.transform(X_train).astype(np.float32)
    X_val = scaler.transform(X_val).astype(np.float32)

    flatten = cfg.arch == "mlp"
    if flatten:
        X_train = X_train.reshape(len(X_train), -1)
        X_val = X_val.reshape(len(X_val), -1)

    generator = torch.Generator().manual_seed(cfg.seed)
    loader = DataLoader(
        TensorDataset(_to_tensor(X_train)),
        batch_size=cfg.batch_size,
        shuffle=True,
        generator=generator,
    )
    X_val_t = _to_tensor(X_val).to(device)

    model = build_model(
        arch=cfg.arch,
        n_features=len(ALL_FEATURES),
        window=cfg.window,
        latent_dim=cfg.latent_dim,
        hidden_dims=cfg.hidden_dims,
        dropout=cfg.dropout,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=3
    )
    criterion = torch.nn.MSELoss()

    history: list[dict] = []
    best_val = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        running = 0.0
        count = 0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch), batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            running += loss.item() * batch.size(0)
            count += batch.size(0)
        train_loss = running / max(count, 1)

        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), X_val_t).item()
        scheduler.step(val_loss)

        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        if epoch_callback is not None:
            epoch_callback(epoch, train_loss, val_loss)

        if val_loss < best_val - cfg.min_delta:
            best_val = val_loss
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if verbose and (epoch == 1 or epoch % 10 == 0):
            print(
                f"Эпоха {epoch:3d} | train MSE {train_loss:.6f} | "
                f"val MSE {val_loss:.6f} | lr {optimizer.param_groups[0]['lr']:.2e}"
            )

        if epochs_no_improve >= cfg.patience:
            if verbose:
                print(f"Ранняя остановка на эпохе {epoch} (patience={cfg.patience}).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # --- сохранение артефактов ---
    bundle = {
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "arch": cfg.arch,
        "window": cfg.window,
        "latent_dim": cfg.latent_dim,
        "hidden_dims": list(cfg.hidden_dims),
        "dropout": cfg.dropout,
        "features": list(ALL_FEATURES),
        "scaler": scaler.to_dict(),
        "train_config": cfg.as_dict(),
        "best_val_loss": best_val,
    }
    from .checkpoint import save_checkpoint

    save_checkpoint(bundle, model_path)

    hist_df = pd.DataFrame(history)
    hist_df.to_csv(cfg.report_dir / "training_history.csv", index=False)

    plt.figure(figsize=(8, 4))
    plt.plot(hist_df["epoch"], hist_df["train_loss"], label="Обучающая выборка")
    plt.plot(hist_df["epoch"], hist_df["val_loss"], label="Валидационная выборка")
    plt.xlabel("Эпоха")
    plt.ylabel("MSE")
    plt.yscale("log")
    plt.title("Кривые обучения автоэнкодера")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(cfg.report_dir / "training_history.png", dpi=150)
    plt.close()

    info = {
        "model_path": str(model_path),
        "history": history,
        "best_val_loss": best_val,
        "epochs_trained": len(history),
        "parameters": count_parameters(model),
        "train_windows": int(len(X_train)),
        "val_windows": int(len(X_val)),
        "device": str(device),
    }
    info_path = model_path.parent / "train_info.json"
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    if verbose:
        print(
            f"\nГотово. Лучший val MSE: {best_val:.6f}, "
            f"параметров: {info['parameters']:,}, модель: {model_path}"
        )
    return {**info, "model": model, "scaler": scaler}
