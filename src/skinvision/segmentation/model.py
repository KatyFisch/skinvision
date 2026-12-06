"""Model, loss and scores for lesion segmentation."""

import segmentation_models_pytorch as smp
import torch
from torch import nn

from skinvision.segmentation.config import TrainConfig


def build_model(config: TrainConfig) -> nn.Module:
    """Create the segmentation model described by `config` (one output channel: lesion logits)."""
    options = {}
    if config.decoder_attention is not None:
        options["decoder_attention_type"] = config.decoder_attention

    return smp.create_model(
        arch=config.architecture, encoder_name=config.encoder, encoder_weights=config.encoder_weights, in_channels=3, classes=1, **options
    )


class SegmentationLoss(nn.Module):
    """Binary cross-entropy plus Dice loss, both computed from logits.

    BCE scores every pixel on its own; Dice loss scores the overlap of the whole
    predicted and true lesion, so small lesions count as much as large ones.
    """

    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = smp.losses.DiceLoss(mode="binary", from_logits=True)

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return self.bce(logits, target) + self.dice(logits, target)


def segmentation_scores(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-image Dice and IoU of the thresholded prediction (one value per image).

    Dice = 2|A ∩ B| / (|A| + |B|),  IoU = |A ∩ B| / |A ∪ B|
    """
    pred = (torch.sigmoid(logits) > threshold).float()

    intersection = (pred * target).sum(dim=(1, 2, 3))
    total = pred.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3))  # |A| + |B|
    union = total - intersection  # |A ∪ B|

    dice = (2 * intersection + 1e-7) / (total + 1e-7)
    iou = (intersection + 1e-7) / (union + 1e-7)
    return dice, iou
