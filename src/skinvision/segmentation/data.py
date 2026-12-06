"""Data for the lesion segmentation model: image list, split, augmentation and loaders."""

import random
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from skinvision.segmentation.config import DATA_DIR, TrainConfig

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406])
IMAGENET_STD = np.array([0.229, 0.224, 0.225])


def load_isic2017_segmentation(data_dir: Path = DATA_DIR) -> pd.DataFrame:
    """List all ISIC 2017 training images with their lesion masks.

    Unlike final_data.csv, which keeps only MEL and NV for the classifiers,
    this includes the seborrheic keratosis (SK) images: segmenting a lesion
    does not depend on its diagnosis. Paths are relative to `data_dir`. Run
    preprocessing/resize_isic.py first.

    Returns one row per image with image_id, diagnosis (MEL, NV or SK), path
    and path_segmentation.
    """
    labels = pd.read_csv(Path(data_dir) / "ISIC-2017_Training_Part3_GroundTruth.csv")

    diagnosis = np.select([labels["melanoma"] == 1, labels["seborrheic_keratosis"] == 1], ["MEL", "SK"], default="NV")

    return pd.DataFrame(
        {
            "image_id": labels["image_id"],
            "diagnosis": diagnosis,
            "path": [Path("ISIC-2017_Training_resizedImages") / f"{i}.jpg" for i in labels["image_id"]],
            "path_segmentation": [Path("ISIC-2017_Training_resizedSegmentation") / f"{i}_segmentation.png" for i in labels["image_id"]],
        }
    )


def split_data(df: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Random split: 70% training, 15% validation, 15% test (1400 / 300 / 300 images)."""
    df_train, df_rest = train_test_split(df, test_size=0.30, random_state=seed, shuffle=True)
    df_val, df_test = train_test_split(df_rest, test_size=0.50, random_state=seed, shuffle=True)
    return df_train, df_val, df_test


def build_train_transforms() -> A.Compose:
    """Online random augmentation for the training images.

    The pipeline is applied anew every time a training image is loaded, so each
    epoch sees a different random variant of every image. Each transform fires
    with probability p and draws its parameters at random; heavy stacks of
    transforms are therefore rare. Validation and test data are not augmented.

    Seed it with `seed_augmentation`, not `A.Compose(seed=...)`.
    """
    return A.Compose(
        [
            # Geometric transformations
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Affine(
                scale=(0.95, 1.05),
                translate_percent=(-0.03, 0.03),
                rotate=(-7, 7),
                shear=(-3, 3),
                interpolation=cv2.INTER_LINEAR,
                mask_interpolation=cv2.INTER_NEAREST,
                border_mode=cv2.BORDER_CONSTANT,
                fill=0,
                fill_mask=0,
                p=0.5,
            ),
            # Image appearance
            A.OneOf(
                [
                    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.15),
                    A.RandomGamma(gamma_limit=(80, 120)),
                    A.CLAHE(clip_limit=2.0),
                ],
                p=0.5,
            ),
            # Blur
            A.OneOf([A.GaussianBlur(blur_limit=(3, 5)), A.MotionBlur(blur_limit=(3, 5))], p=0.2),
            # Noise
            A.GaussNoise(std_range=(0.05, 0.1), p=0.2),
            # Colors. Hue shifts above about ±0.03 turn skin yellow-green or deep red
            A.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.4, hue=0.03, p=0.3),
        ]
    )


class ISICDataset(Dataset):
    """Segmentation dataset with optional online augmentation.

    `transforms` is an albumentations pipeline applied anew every time an image
    is loaded (None for validation and test). Images are resized to
    `image_size`, normalized with the ImageNet mean and standard deviation, and
    returned as (3, H, W) tensors; masks as binary (1, H, W) tensors.
    """

    def __init__(self, df: pd.DataFrame, image_size=(512, 384), transforms=None, data_dir: Path = DATA_DIR):
        self.df = df.reset_index(drop=True)
        self.image_size = tuple(image_size)
        self.transforms = transforms
        self.data_dir = Path(data_dir)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image = Image.open(self.data_dir / row["path"]).convert("RGB")
        mask = Image.open(self.data_dir / row["path_segmentation"]).convert("L")

        # Augmentation: a new random draw on every call
        if self.transforms is not None:
            augmented = self.transforms(image=np.array(image), mask=np.array(mask))
            image = Image.fromarray(augmented["image"])
            mask = Image.fromarray(augmented["mask"])

        image = image.resize(self.image_size, Image.Resampling.BILINEAR)
        mask = mask.resize(self.image_size, Image.Resampling.NEAREST)

        image = np.array(image).astype(np.float32) / 255.0
        image = ((image - IMAGENET_MEAN) / IMAGENET_STD).astype(np.float32)
        mask = (np.array(mask) > 127).astype(np.float32)

        image = torch.from_numpy(image).permute(2, 0, 1)
        mask = torch.from_numpy(mask).unsqueeze(0)
        return image, mask


def seed_augmentation(transforms: A.Compose, seed: int) -> None:
    """Seed an albumentations pipeline reproducibly.

    Use this instead of `A.Compose(..., seed=...)`. In albumentations 2.0.8 the
    `seed` argument gives every transform its own generator started from the
    same seed, so all transforms make identical random draws (e.g. horizontal
    and vertical flip always happen together). Here all transforms share one
    random stream, so their draws are independent.
    """
    transforms.set_random_state(np.random.default_rng(seed), random.Random(seed))


def seed_worker(worker_id: int) -> None:
    """Give every DataLoader worker its own random seed.

    Each worker receives a copy of the dataset, including the augmentation
    pipeline and its random generator. Without reseeding, all workers would
    draw the same augmentations. PyTorch gives each worker a distinct seed
    derived from the main process's torch seed, so runs stay reproducible.
    """
    worker_info = torch.utils.data.get_worker_info()
    seed = worker_info.seed % 2**32

    random.seed(seed)
    np.random.seed(seed)

    transforms = getattr(worker_info.dataset, "transforms", None)
    if transforms is not None:
        seed_augmentation(transforms, seed)


def create_dataloaders(
    config: TrainConfig, data_dir: Path = DATA_DIR, pin_memory: bool = False, max_images: int | None = None
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Load the image list, split it and return the train, validation and test loaders.

    Only the training loader augments. `max_images` keeps only the first images
    of each split, for quick smoke tests; leave it None for real runs.
    """
    df_train, df_val, df_test = split_data(load_isic2017_segmentation(data_dir), config.split_seed)
    if max_images is not None:
        df_train, df_val, df_test = df_train[:max_images], df_val[:max_images], df_test[:max_images]

    train_transforms = build_train_transforms()
    seed_augmentation(train_transforms, config.random_seed)

    workers = config.num_workers
    loader_options = {
        "batch_size": config.batch_size,
        "num_workers": workers,
        "pin_memory": pin_memory,  # page-locked memory: faster copies to the GPU
        "worker_init_fn": seed_worker if workers > 0 else None,
        # Keep the workers alive between epochs; starting processes is slow on Windows
        "persistent_workers": workers > 0,
    }

    train_loader = DataLoader(ISICDataset(df_train, config.image_size, train_transforms, data_dir), shuffle=True, **loader_options)
    val_loader = DataLoader(ISICDataset(df_val, config.image_size, data_dir=data_dir), shuffle=False, **loader_options)
    # The test set is used once, so its workers need not stay alive
    test_loader = DataLoader(
        ISICDataset(df_test, config.image_size, data_dir=data_dir), shuffle=False, **{**loader_options, "persistent_workers": False}
    )
    return train_loader, val_loader, test_loader
