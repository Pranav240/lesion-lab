"""Train one arm on one outer fold, choosing the learning rate inside that fold.

Nothing here reports a score on the outer fold. It only saves raw logits; the report step reads
them later. The outer fold is predicted once, by the learning rate that won on inner validation.
"""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from lesionlab.config import CLASSES, REPO_ROOT, SEED
from lesionlab.data.images import LesionImages, eval_transform, train_transform
from lesionlab.data.splits import fold_indices
from lesionlab.models.nets import ARMS, build

LOGIT_COLUMNS = [f"logit_{c}" for c in CLASSES]


@dataclass(frozen=True)
class Recipe:
    """The same recipe and the same tuning budget for every arm."""

    learning_rates: tuple[float, ...] = (1e-4, 3e-4, 1e-3)
    max_epochs: int = 30
    patience: int = 8
    batch_size: int = 64
    weight_decay: float = 1e-4
    weight_power: float = 0.5  # class weight = (1 / class share) ** power


def class_weights(labels: np.ndarray, power: float) -> np.ndarray:
    """Rarer classes weigh more. Scaled so the average weight over the training images is 1."""
    counts = np.bincount(labels, minlength=len(CLASSES))
    if (counts == 0).any():
        raise ValueError("a class has no training images")
    w = (len(labels) / counts) ** power
    return w / w[labels].mean()


def code_version() -> str:
    """The commit that produced a run, marked if files were changed since."""
    cmd = ["git", "describe", "--always", "--tags", "--dirty", "--abbrev=40"]
    done = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, check=False)
    return done.stdout.strip() or "unknown"


def seed_everything(seed: int) -> None:
    np.random.seed(seed)  # noqa: NPY002 - torchvision helpers may use the global generator
    torch.manual_seed(seed)


def _loader(ds: LesionImages, recipe: Recipe, shuffle: bool, workers: int, seed: int) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=recipe.batch_size,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed),
        # A final batch of one image would break batch normalisation.
        drop_last=shuffle and len(ds) % recipe.batch_size == 1,
    )


@torch.inference_mode()
def predict(net: nn.Module, loader: DataLoader, device: torch.device) -> tuple:
    """Return (row numbers, labels, logits)."""
    net.eval()
    rows, labels, logits = [], [], []
    for x, y, row in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = net(x.to(device, non_blocking=True))
        rows.append(row)
        labels.append(y)
        logits.append(out.float().cpu())
    return tuple(torch.cat(p).numpy() for p in (rows, labels, logits))


def train_one(
    arm: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    weights: np.ndarray,
    lr: float,
    recipe: Recipe,
    device: torch.device,
    seed: int,
    download: bool = True,
) -> tuple[dict, list[dict]]:
    """Return the state with the lowest inner-validation loss, and the epoch history."""
    seed_everything(seed)
    net = build(arm, download=download).to(device)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
    optimiser = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=recipe.weight_decay)
    steps = recipe.max_epochs * len(train_loader)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=steps)
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    best = {"val_loss": float("inf"), "epoch": -1, "state": None}
    history: list[dict] = []
    for epoch in range(recipe.max_epochs):
        net.train()
        start, total, seen = time.perf_counter(), 0.0, 0
        for x, y, _ in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimiser.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                loss = loss_fn(net(x), y)
            scaler.scale(loss).backward()
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            total, seen = total + loss.item() * len(y), seen + len(y)
        _, y_val, z_val = predict(net, val_loader, device)
        val_loss = nn.functional.cross_entropy(
            torch.from_numpy(z_val),
            torch.from_numpy(y_val),
            weight=torch.tensor(weights, dtype=torch.float32),
        ).item()
        if not np.isfinite(val_loss):
            break  # this learning rate diverged; keep the best state so far
        history.append(
            {
                "epoch": epoch,
                "train_loss": total / seen,
                "val_loss": val_loss,
                "seconds": time.perf_counter() - start,
            }
        )
        if val_loss < best["val_loss"]:
            state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
            best = {"val_loss": val_loss, "epoch": epoch, "state": state}
        elif epoch - best["epoch"] >= recipe.patience:
            break
    return best, history


def run_fold(
    arm: str,
    k: int,
    meta: pd.DataFrame,
    images: np.ndarray,
    out: Path,
    recipe: Recipe | None = None,
    device: torch.device | None = None,
    workers: int = 2,
    download: bool = True,
) -> Path:
    """Tune on inner validation, then save inner-validation and outer-fold logits once."""
    recipe = recipe or Recipe()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    folder = out / arm / f"fold{k}"
    done = folder / "run.json"
    if done.exists():
        print(f"skip {arm} fold {k}: already finished")
        return folder
    folder.mkdir(parents=True, exist_ok=True)

    idx = fold_indices(meta, k)
    labels = meta["label"].to_numpy()
    weights = class_weights(labels[idx.train], recipe.weight_power)
    size, seed = ARMS[arm].image_size, SEED + 100 * k
    tf_eval = eval_transform(size)
    train_loader = _loader(
        LesionImages(images, labels, idx.train, train_transform(size)), recipe, True, workers, seed
    )
    val_loader = _loader(
        LesionImages(images, labels, idx.val, tf_eval), recipe, False, workers, seed
    )

    best, tried, histories = None, {}, []
    for lr in recipe.learning_rates:
        result, history = train_one(
            arm, train_loader, val_loader, weights, lr, recipe, device, seed, download
        )
        tried[f"{lr:g}"] = {"val_loss": result["val_loss"], "epoch": result["epoch"]}
        histories.append(pd.DataFrame(history).assign(lr=lr))
        print(f"{arm} fold {k} lr {lr:g}: {len(history)} epochs, best epoch {result['epoch']}")
        if result["state"] is not None and (best is None or result["val_loss"] < best["val_loss"]):
            best = {**result, "lr": lr}
    if best is None:
        raise RuntimeError(f"{arm} fold {k}: every learning rate diverged")

    net = build(arm, download=False).to(device)
    net.load_state_dict(best["state"])
    test_loader = _loader(
        LesionImages(images, labels, idx.test, tf_eval), recipe, False, workers, seed
    )
    parts = []
    for part, loader in (("val", val_loader), ("test", test_loader)):
        rows, _, logits = predict(net, loader, device)
        frame = pd.DataFrame(logits, columns=LOGIT_COLUMNS)
        frame.insert(0, "image_id", meta["image_id"].to_numpy()[rows])
        frame.insert(0, "part", part)
        frame.insert(0, "fold", k)
        parts.append(frame)
    pd.concat(parts).to_csv(folder / "logits.csv", index=False, float_format="%.6g")
    pd.concat(histories).to_csv(folder / "history.csv", index=False, float_format="%.6g")
    torch.save(best["state"], folder / "model.pt")
    info = {
        "arm": arm,
        "fold": k,
        "chosen_lr": best["lr"],
        "best_epoch": best["epoch"],
        "tried": tried,
        "class_weights": weights.tolist(),
        "recipe": asdict(recipe),
        "seed": seed,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "code": code_version(),
        "images": {"train": len(idx.train), "val": len(idx.val), "test": len(idx.test)},
    }
    # Written last: its presence means this fold is complete, so a restart can skip it.
    done.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return folder
