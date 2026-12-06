"""Training configuration for the lesion segmentation model.

One `TrainConfig` describes one training run completely: architecture,
optimizer, schedule, data split and random seeds. The hyperparameter search
(`tune.py`) saves the winning config as JSON; the notebook loads that file and
trains exactly the same model again.
"""

import dataclasses
import json
import os
from dataclasses import dataclass
from pathlib import Path

# Needed for reproducible matrix multiplications on the GPU (cuBLAS). It must be
# set before CUDA starts, so it is set when this package is imported.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = PROJECT_ROOT / "data"
EXPERIMENTS_DIR = DATA_DIR / "experiments" / "segmentation"  # tuning runs (ignored by git)
MODELS_DIR = PROJECT_ROOT / "models" / "segmentation"  # notebook outputs
BEST_CONFIG_PATH = MODELS_DIR / "best_config.json"  # written by tune.py, read by the notebook


@dataclass
class TrainConfig:
    # Model
    architecture: str = "Unet"  # any smp architecture, e.g. "UnetPlusPlus"
    encoder: str = "resnet34"
    encoder_weights: str | None = "imagenet"
    # scSE attention in every decoder block; None = no attention.
    # Only Unet and UnetPlusPlus support it.
    decoder_attention: str | None = "scse"

    # Data
    image_size: tuple[int, int] = (512, 384)  # (width, height); both divisible by 32
    batch_size: int = 8

    # Optimizer (AdamW)
    learning_rate: float = 1e-4
    weight_decay: float = 1e-2  # AdamW's default

    # Training length: early stopping usually ends training before `epochs`
    epochs: int = 50
    early_stopping_patience: int = 8  # epochs without a better validation loss

    # Fine-tuning: train only the decoder for the first epochs (0 = never freeze)
    freeze_encoder_epochs: int = 3

    # ReduceLROnPlateau on validation loss; lr_factor = 1.0 keeps the learning rate constant
    lr_factor: float = 0.5
    lr_patience: int = 2
    min_lr: float = 1e-6

    # Speed
    num_workers: int = 4  # background processes that load and augment images
    mixed_precision: bool = True  # bfloat16 on the GPU

    # Reproducibility
    random_seed: int = 42  # model initialization, augmentation, batch order
    split_seed: int = 42  # train/validation/test split; fixed so every run sees the same split
    deterministic: bool = True  # deterministic GPU algorithms: same config, same model

    def __post_init__(self):
        # JSON has no tuples
        self.image_size = tuple(self.image_size)


def save_config(config: TrainConfig, path: Path, **info) -> None:
    """Save `config` as JSON. Keyword arguments are stored under "info" (e.g. where the config came from)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {"config": dataclasses.asdict(config)}
    if info:
        content["info"] = info
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def load_config(path: Path = BEST_CONFIG_PATH) -> TrainConfig:
    """Load a config saved by `save_config`."""
    return TrainConfig(**json.loads(Path(path).read_text(encoding="utf-8"))["config"])


def load_config_info(path: Path = BEST_CONFIG_PATH) -> dict:
    """The extra information stored with a config, e.g. its validation loss in the tuning run."""
    return json.loads(Path(path).read_text(encoding="utf-8")).get("info", {})
