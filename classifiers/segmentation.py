"""Load the lesion U-Net and produce a mask aligned with the clinical photo.

Two checkpoint formats are supported:
- a training folder from the segmentation notebook (models/segmentation/), with
  config.json and checkpoint.pth; the model is rebuilt from the config, so any
  tuned architecture works;
- the legacy ResNet-18 U-Net exported as one .pth file (or its extracted
  folder), as in the demo-checkpoints-v1 bundle.
"""

from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import segmentation_models_pytorch as smp
import torch
from PIL import Image
from segmentation_models_pytorch.base.heads import SegmentationHead
from segmentation_models_pytorch.base.modules import Activation, Attention, Conv2dReLU
from segmentation_models_pytorch.decoders.unet.decoder import UnetDecoder, UnetDecoderBlock
from segmentation_models_pytorch.encoders.resnet import ResNetEncoder
from torch import nn
from torchvision.models.resnet import BasicBlock

from classifiers.encoders import imagenet_normalize
from skinvision.segmentation import build_model, load_config

SEGMENTATION_SIZE = (512, 384)

# The notebook also exports a serialized U-Net. Limit that loader to the
# exact module classes used by this checkpoint, then use its state dict.
UNET_CLASSES = [
    smp.Unet,
    SegmentationHead,
    Activation,
    Attention,
    Conv2dReLU,
    UnetDecoder,
    UnetDecoderBlock,
    ResNetEncoder,
    BasicBlock,
    nn.ReLU,
    nn.BatchNorm2d,
    nn.ModuleList,
    nn.Sequential,
    nn.Conv2d,
    nn.Identity,
    nn.MaxPool2d,
]


def load_checkpoint(path: Path) -> nn.Module | dict[str, torch.Tensor]:
    with torch.serialization.safe_globals(UNET_CLASSES):
        if path.is_file():
            return torch.load(path, map_location="cpu", weights_only=True)

        # A .pth opened as a ZIP may arrive as an extracted folder on macOS.
        with BytesIO() as packed:
            with ZipFile(packed, "w", strict_timestamps=False) as archive:
                for name in ("data.pkl", "byteorder", "version", ".format_version", ".storage_alignment", ".data/serialization_id"):
                    if (path / name).is_file():
                        archive.write(path / name, f"checkpoint/{name}")
                for storage in (path / "data").iterdir():
                    if storage.name.isdecimal():
                        archive.write(storage, f"checkpoint/data/{storage.name}")
            packed.seek(0)
            return torch.load(packed, map_location="cpu", weights_only=True)


def is_training_folder(path: Path) -> bool:
    """True for a folder written by skinvision.segmentation.train (config.json + checkpoint.pth)."""
    return (path / "config.json").is_file() and (path / "checkpoint.pth").is_file()


class LesionSegmenter:
    def __init__(self, checkpoint: Path, device: torch.device) -> None:
        if is_training_folder(checkpoint):
            config = load_config(checkpoint / "config.json")
            config.encoder_weights = None  # the checkpoint holds all weights
            model = build_model(config)
            model.load_state_dict(torch.load(checkpoint / "checkpoint.pth", map_location="cpu", weights_only=True))
            self.size = config.image_size
        else:
            saved = load_checkpoint(checkpoint)
            if isinstance(saved, nn.Module):
                model = saved  # a whole serialized U-Net carries its own architecture
            else:
                model = smp.Unet(encoder_name="resnet18", encoder_weights=None, in_channels=3, classes=1)
                model.load_state_dict(saved)
            self.size = SEGMENTATION_SIZE
        self.model = model.eval().to(device)
        self.device = device

    @torch.inference_mode()
    def mask(self, photo: Image.Image) -> Image.Image:
        resized = photo.resize(self.size, Image.Resampling.BILINEAR)
        tensor = imagenet_normalize(resized).unsqueeze(0).to(self.device)
        logits = self.model(tensor)
        aligned = nn.functional.interpolate(logits, size=(photo.height, photo.width), mode="bilinear", align_corners=False)
        foreground = aligned[0, 0].gt(0).to(torch.uint8).mul(255).cpu().numpy()
        return Image.fromarray(foreground)
