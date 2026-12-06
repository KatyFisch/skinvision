"""Evaluation of a trained segmentation model."""

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from skinvision.segmentation.model import SegmentationLoss, segmentation_scores
from skinvision.segmentation.train import run_epoch


def evaluate(model: nn.Module, loader: DataLoader, device: str, use_amp: bool = True) -> dict[str, float]:
    """Mean loss, Dice and IoU per image over `loader`."""
    use_amp = use_amp and device == "cuda"
    loss, dice, iou = run_epoch(model, loader, SegmentationLoss(), device, use_amp)
    return {"loss": loss, "dice": dice, "iou": iou}


def score_per_image(model: nn.Module, loader: DataLoader, device: str, use_amp: bool = True) -> pd.DataFrame:
    """Dice and IoU for every image in `loader` (which must not shuffle).

    Returns one row per image: index (position in loader.dataset), image_id,
    diagnosis, dice and iou.
    """
    use_amp = use_amp and device == "cuda"
    model.eval()
    dice_all, iou_all = [], []

    with torch.no_grad():
        for images, masks in loader:
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)

            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=use_amp):
                predictions = model(images)

            dice, iou = segmentation_scores(predictions.float(), masks)
            dice_all.append(dice.cpu())
            iou_all.append(iou.cpu())

    scores = loader.dataset.df[["image_id", "diagnosis"]].copy()
    scores.insert(0, "index", range(len(scores)))
    scores["dice"] = torch.cat(dice_all).numpy()
    scores["iou"] = torch.cat(iou_all).numpy()
    return scores
