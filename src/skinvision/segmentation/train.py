"""Training loop for the lesion segmentation model.

`train(config)` is the only way a model is trained: the hyperparameter search
calls it for every trial and the notebook calls it with the winning config, so
both run exactly the same code.
"""

import copy
import json
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.data import DataLoader

from skinvision.segmentation.config import TrainConfig, save_config
from skinvision.segmentation.data import create_dataloaders
from skinvision.segmentation.model import SegmentationLoss, build_model, segmentation_scores


@dataclass
class TrainingResult:
    model: nn.Module  # with the weights of the best epoch
    history: pd.DataFrame  # one row per epoch
    best_epoch: int
    best_val_loss: float
    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch, and optionally use deterministic GPU algorithms.

    Some GPU operations (e.g. convolution gradients) have several algorithms;
    the fastest ones add numbers in a varying order, so two runs can drift
    apart by rounding errors. `deterministic` picks reproducible algorithms.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds the GPU

    torch.backends.cudnn.benchmark = False  # benchmarking may pick different algorithms per run
    torch.backends.cudnn.deterministic = deterministic
    # warn_only: the few operations without a deterministic version warn instead of failing
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def set_encoder_frozen(model: nn.Module, frozen: bool) -> None:
    """Freeze or unfreeze the pretrained encoder.

    Frozen weights get no gradients, so AdamW leaves them unchanged (it skips
    parameters without a gradient, including weight decay).
    """
    for parameter in model.encoder.parameters():
        parameter.requires_grad = not frozen


def encoder_is_frozen(model: nn.Module) -> bool:
    return not any(parameter.requires_grad for parameter in model.encoder.parameters())


def run_epoch(
    model: nn.Module, loader: DataLoader, loss_fn: nn.Module, device: str, use_amp: bool, optimizer: torch.optim.Optimizer | None = None
) -> tuple[float, float, float]:
    """Run one pass over `loader`; train if an optimizer is given.

    Returns the mean loss, Dice and IoU per image.
    """
    training = optimizer is not None

    if training:
        model.train()
        if encoder_is_frozen(model):
            # Keep the encoder's BatchNorm statistics fixed too, so the frozen encoder stays exactly as pretrained
            model.encoder.eval()
    else:
        model.eval()

    total_loss = total_dice = total_iou = 0.0

    for images, masks in loader:
        # non_blocking: with pinned memory, the copy to the GPU runs in the background
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            # Mixed precision: the forward pass runs in bfloat16 where that is safe
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                predictions = model(images)

            # Loss and metrics in full float32 precision
            predictions = predictions.float()
            loss = loss_fn(predictions, masks)

            if training:
                loss.backward()
                optimizer.step()

        dice, iou = segmentation_scores(predictions.detach(), masks)

        total_loss += loss.item() * images.size(0)
        total_dice += dice.sum().item()
        total_iou += iou.sum().item()

    n = len(loader.dataset)
    return total_loss / n, total_dice / n, total_iou / n


def train(
    config: TrainConfig,
    output_dir: Path | None = None,
    device: str | None = None,
    save_checkpoint: bool = True,
    on_epoch: Callable[[int, float], None] | None = None,
    max_images: int | None = None,
    verbose: bool = True,
) -> TrainingResult:
    """Train a segmentation model as described by `config`.

    Seeds everything, builds the data loaders and the model, then trains with
    encoder freezing, a learning-rate schedule and early stopping on the
    validation loss. The model with the lowest validation loss is kept.

    output_dir: if given, receives config.json, history.csv (after every
        epoch), checkpoint.pth (best epoch, if `save_checkpoint`) and
        metrics.json (when training ends).
    on_epoch: called after every epoch with (epoch, validation loss); the
        hyperparameter search uses it to stop unpromising runs early.
    max_images: use only this many images per split (smoke tests only).
    """
    device = device or default_device()
    use_amp = config.mixed_precision and device == "cuda"
    start_time = time.time()

    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        save_config(config, output_dir / "config.json")

    # Everything random happens after this line, in a fixed order: data, model, training
    seed_everything(config.random_seed, config.deterministic)

    train_loader, val_loader, test_loader = create_dataloaders(config, pin_memory=device == "cuda", max_images=max_images)

    model = build_model(config).to(device)
    loss_fn = SegmentationLoss()
    optimizer = AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)

    # Reduce the learning rate by lr_factor whenever the validation loss has not
    # improved for lr_patience epochs; lr_factor = 1.0 means a constant learning rate
    scheduler = None
    if config.lr_factor < 1.0:
        scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=config.lr_factor, patience=config.lr_patience, min_lr=config.min_lr)

    history = []
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    epochs_without_improvement = 0

    try:
        for epoch in range(1, config.epochs + 1):
            lr = optimizer.param_groups[0]["lr"]  # learning rate used in this epoch

            # First train only the decoder on top of the pretrained encoder, then the whole model
            frozen = epoch <= config.freeze_encoder_epochs
            set_encoder_frozen(model, frozen)

            train_loss, train_dice, train_iou = run_epoch(model, train_loader, loss_fn, device, use_amp, optimizer)
            val_loss, val_dice, val_iou = run_epoch(model, val_loader, loss_fn, device, use_amp)

            history.append(
                {
                    "epoch": epoch,
                    "lr": lr,
                    "encoder_frozen": frozen,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "train_dice": train_dice,
                    "val_dice": val_dice,
                    "train_iou": train_iou,
                    "val_iou": val_iou,
                }
            )
            # Save the history after every epoch, so it survives an interrupted run
            if output_dir is not None:
                pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)

            if verbose:
                print(
                    f"Epoch {epoch:02d}/{config.epochs} | LR: {lr:.1e}{' (encoder frozen)' if frozen else ''} | "
                    f"Loss {train_loss:.4f} / {val_loss:.4f} | Dice {train_dice:.4f} / {val_dice:.4f} | "
                    f"IoU {train_iou:.4f} / {val_iou:.4f}  (train / val)",
                    flush=True,
                )

            # Keep the model with the lowest validation loss
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                epochs_without_improvement = 0
                best_state = copy.deepcopy(model.state_dict())
                if output_dir is not None and save_checkpoint:
                    torch.save(best_state, output_dir / "checkpoint.pth")
            elif not frozen:
                epochs_without_improvement += 1

            if on_epoch is not None:
                on_epoch(epoch, val_loss)

            # The schedule and early stopping start once the whole model trains: while the
            # encoder is frozen, a stalling validation loss says nothing about the full model
            if frozen:
                continue

            if scheduler is not None:
                scheduler.step(val_loss)

            if epochs_without_improvement >= config.early_stopping_patience:
                if verbose:
                    print(f"Early stopping: no improvement in validation loss for {epochs_without_improvement} epochs.")
                break
    finally:
        # Stop the background workers of the training and validation loaders. With
        # persistent_workers they would otherwise live on, e.g. through a whole
        # hyperparameter search. Iterating a loader again starts new workers.
        for loader in (train_loader, val_loader):
            loader._iterator = None

    model.load_state_dict(best_state)
    history = pd.DataFrame(history)
    best = history.loc[history["epoch"] == best_epoch].iloc[0]

    if output_dir is not None:
        metrics = {
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_val_dice": float(best["val_dice"]),
            "best_val_iou": float(best["val_iou"]),
            "epochs_trained": len(history),
            "minutes": (time.time() - start_time) / 60,
        }
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    if verbose:
        print(f"Best epoch: {best_epoch} (validation loss {best_val_loss:.4f}), {(time.time() - start_time) / 60:.1f} minutes.")

    return TrainingResult(model, history, best_epoch, best_val_loss, train_loader, val_loader, test_loader)
