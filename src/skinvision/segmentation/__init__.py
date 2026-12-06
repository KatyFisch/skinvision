"""Lesion segmentation: data, model, training and hyperparameter search.

See notebooks/segmentation.ipynb for an overview of the files.
"""

from skinvision.segmentation.config import (
    BEST_CONFIG_PATH,
    DATA_DIR,
    EXPERIMENTS_DIR,
    MODELS_DIR,
    TrainConfig,
    load_config,
    load_config_info,
    save_config,
)
from skinvision.segmentation.data import (
    ISICDataset,
    build_train_transforms,
    create_dataloaders,
    load_isic2017_segmentation,
    seed_augmentation,
    split_data,
)
from skinvision.segmentation.evaluate import evaluate, score_per_image
from skinvision.segmentation.model import SegmentationLoss, build_model, segmentation_scores
from skinvision.segmentation.train import TrainingResult, default_device, train

__all__ = [
    "BEST_CONFIG_PATH",
    "DATA_DIR",
    "EXPERIMENTS_DIR",
    "MODELS_DIR",
    "ISICDataset",
    "SegmentationLoss",
    "TrainConfig",
    "TrainingResult",
    "build_model",
    "build_train_transforms",
    "create_dataloaders",
    "default_device",
    "evaluate",
    "load_config",
    "load_config_info",
    "load_isic2017_segmentation",
    "save_config",
    "score_per_image",
    "seed_augmentation",
    "segmentation_scores",
    "split_data",
    "train",
]
