"""Plots for the lesion segmentation notebook.

Each plotting function builds and returns a matplotlib figure without calling
`plt.show()`. In a notebook the figure appears at the end of the cell; outside
a notebook, save it with `fig.savefig(...)`.
"""

from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd
import torch
from matplotlib import pyplot as plt
from matplotlib.figure import Figure
from torch.utils.data import DataLoader, Dataset
from torchview import draw_graph

# ImageNet normalization used by the segmentation datasets
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

METRIC_NAMES = {"iou": "IoU", "dice": "Dice", "loss": "Loss"}


def denormalize(image: torch.Tensor) -> np.ndarray:
    """Turn a normalized (3, H, W) image tensor into an (H, W, 3) array in [0, 1]."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    image = image.detach().cpu() * std + mean
    return image.clamp(0, 1).permute(1, 2, 0).numpy()


def show_augmentations(dataset: Dataset, idx: int = 0, rows: int = 8, cols: int = 8, show_mask: bool = False) -> Figure:
    """
    Show rows * cols random augmentations of one training image.

    Each `dataset[idx]` call draws a new augmentation, as happens every epoch.
    Set `show_mask` to overlay the augmented mask.
    """
    fig, axes = plt.subplots(rows, cols, figsize=(18 * cols / 8, 18 * rows / 8), squeeze=False)

    for ax in axes.flat:
        image, mask = dataset[idx]

        ax.imshow(denormalize(image))
        if show_mask:
            ax.imshow(mask.squeeze().cpu().numpy(), alpha=0.3, cmap="jet")
        ax.axis("off")

    fig.tight_layout()
    return fig


def plot_training_history(history: Mapping[str, Sequence[float]], best_epoch: int | None = None) -> Figure:
    """Plot loss, Dice and IoU per epoch for training and validation in one plot.

    Training is gray and validation black; loss is solid, Dice dotted and IoU
    dashed. `history` needs the keys train_loss, val_loss, train_dice,
    val_dice, train_iou and val_iou (a dict of lists or a DataFrame). Pass
    `best_epoch` (counted from 1) to mark the epoch of the saved model.
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    epochs = np.arange(1, len(history["train_loss"]) + 1)
    splits = {"train": ("Train", "0.6"), "val": ("Val", "black")}
    metrics = {"loss": ("loss", "-"), "dice": ("Dice", ":"), "iou": ("IoU", "--")}

    for metric, (metric_label, linestyle) in metrics.items():
        for split, (split_label, color) in splits.items():
            ax.plot(
                epochs, history[f"{split}_{metric}"], color=color, linestyle=linestyle, linewidth=1.8, label=f"{split_label} {metric_label}"
            )

    if best_epoch is not None:
        ax.axvline(best_epoch, color="0.8", linewidth=1, zorder=0, label=f"Best epoch ({best_epoch})")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Value")
    ax.set_title("Training history")
    ax.set_xlim(1, max(len(epochs), 2))
    ax.grid(alpha=0.3)
    ax.legend(ncols=2, frameon=False)

    fig.tight_layout()
    return fig


def _predict_masks(model: torch.nn.Module, images: torch.Tensor, device: str | torch.device, threshold: float) -> np.ndarray:
    """Binary predicted masks, shape (N, 1, H, W), for a batch of normalized images."""
    model.eval()

    with torch.no_grad():
        probabilities = torch.sigmoid(model(images.to(device)).float())

    return (probabilities > threshold).cpu().numpy()


def _plot_mask_rows(
    images: torch.Tensor, masks: np.ndarray, predictions: np.ndarray, row_titles: Sequence[str] | None = None, overlay: bool = False
) -> Figure:
    """One row per image: image, ground truth, prediction and, with `overlay`, both outlines on the image."""
    n = len(images)
    cols = 4 if overlay else 3

    fig, axes = plt.subplots(n, cols, figsize=(4 * cols, 3.2 * n), squeeze=False)

    for i in range(n):
        image = denormalize(images[i])

        axes[i, 0].imshow(image)
        axes[i, 0].set_title("Original image" if row_titles is None else row_titles[i], loc="left")

        axes[i, 1].imshow(masks[i, 0], cmap="gray", vmin=0, vmax=1)
        axes[i, 1].set_title("Ground truth")

        axes[i, 2].imshow(predictions[i, 0], cmap="gray", vmin=0, vmax=1)
        axes[i, 2].set_title("Prediction")

        if overlay:
            axes[i, 3].imshow(image)
            # contour needs some variation in the mask; empty masks have no outline
            if masks[i, 0].any():
                axes[i, 3].contour(masks[i, 0], levels=[0.5], colors="lime", linewidths=1.5)
            if predictions[i, 0].any():
                axes[i, 3].contour(predictions[i, 0], levels=[0.5], colors="red", linewidths=1.5)
            axes[i, 3].set_title("Truth (green) vs. prediction (red)")

        for ax in axes[i]:
            ax.axis("off")

    fig.tight_layout()
    return fig


def show_predictions(model: torch.nn.Module, loader: DataLoader, device: str | torch.device, n: int = 4, threshold: float = 0.5) -> Figure:
    """Show image, ground-truth mask and predicted mask for the first `n` images of the loader's first batch."""
    images, masks = next(iter(loader))
    n = min(n, len(images))
    images, masks = images[:n], masks[:n]

    predictions = _predict_masks(model, images, device, threshold)

    return _plot_mask_rows(images, masks.numpy(), predictions)


def plot_iou_histogram(iou: Sequence[float], bins: int = 40, title: str = "Per-image IoU") -> Figure:
    """Histogram of per-image IoU with the mean and median marked."""
    iou = np.asarray(iou, dtype=float)

    fig, ax = plt.subplots(figsize=(8, 4))

    ax.hist(iou, bins=np.linspace(0, 1, bins + 1), color="0.6", edgecolor="white")
    ax.axvline(iou.mean(), color="black", linestyle="-", linewidth=1.5, label=f"Mean {iou.mean():.3f}")
    ax.axvline(np.median(iou), color="black", linestyle="--", linewidth=1.5, label=f"Median {np.median(iou):.3f}")

    ax.set_xlim(0, 1)
    ax.set_xlabel("IoU")
    ax.set_ylabel("Number of images")
    ax.set_title(f"{title} (n = {len(iou)})")
    ax.legend(frameon=False, loc="upper left")

    fig.tight_layout()
    return fig


def show_worst_cases(
    model: torch.nn.Module,
    dataset: Dataset,
    scores: pd.DataFrame,
    device: str | torch.device,
    n: int = 10,
    metric: str = "iou",
    threshold: float = 0.5,
) -> Figure:
    """Gallery of the `n` images with the lowest `metric`.

    `scores` has one row per image with an `index` column (position in
    `dataset`) and the metric column; `image_id` and `diagnosis` columns are
    shown in the row titles if present. Each row shows the image, the ground
    truth, the prediction and both outlines on the image.
    """
    worst = scores.nsmallest(n, metric)

    images, masks = zip(*(dataset[int(i)] for i in worst["index"]))
    images, masks = torch.stack(images), torch.stack(masks)

    predictions = _predict_masks(model, images, device, threshold)

    titles = []
    for _, row in worst.iterrows():
        label = " · ".join(str(row[c]) for c in ("image_id", "diagnosis") if c in row)
        titles.append(f"{label}\n{METRIC_NAMES.get(metric, metric)} {row[metric]:.3f}")

    return _plot_mask_rows(images, masks.numpy(), predictions, row_titles=titles, overlay=True)


def draw_model_graph(model: torch.nn.Module, input_size: tuple[int, ...], graph_name: str = "Model"):
    """Draw the model architecture with torchview and return the Graphviz graph.

    Needs the Graphviz program installed, not only the Python package.
    """
    model_graph = draw_graph(model, input_size=input_size, expand_nested=False, graph_name=graph_name)
    return model_graph.visual_graph
