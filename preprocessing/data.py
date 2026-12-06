import random

import numpy as np
import pandas as pd
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_isic2017_segmentation(data_dir=DATA_DIR):
    """List all ISIC 2017 training images with their lesion masks.

    Unlike final_data.csv, which keeps only MEL and NV for the classifiers,
    this includes the seborrheic keratosis (SK) images: segmenting a lesion
    does not depend on its diagnosis. Paths are relative to `data_dir`, as
    ISICDataset expects. Run preprocessing/resize_isic.py first.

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


class BinClassificationDataset(Dataset):
    def __init__(self, df, image_size=(512, 384)):
        self.df = df.reset_index(drop=True)
        self.image_size = image_size

        # Normalization
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        # Load image
        image = Image.open(DATA_DIR / row["path"]).convert("RGB")
        # Get label
        label = torch.tensor(int(row["MEL"]), dtype=torch.long)

        # Resize (only changes the ISIC data)
        image = image.resize(self.image_size, Image.Resampling.BILINEAR)

        # Convert image to numpy
        image = np.array(image).astype(np.float32) / 255.0

        # Normalize image
        image = ((image - self.mean) / self.std).astype(np.float32)

        # Convert to tensor
        image = torch.from_numpy(image).float().permute(2, 0, 1)

        return image, label


class ISICDataset(Dataset):
    """Segmentation dataset with optional online augmentation.

    `transforms` is a single albumentations pipeline (e.g. `A.Compose`) whose
    transforms have probabilities and random parameters. It is applied anew
    every time an image is loaded, so each epoch sees a different random
    variant of every training image. The dataset length is the number of images.
    """

    def __init__(self, df, image_size=(512, 384), transforms=None):

        self.df = df.reset_index(drop=True)
        self.image_size = image_size

        # ImageNet normalization
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])

        # Augmentation (None for validation and test)
        self.transforms = transforms

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        # Load image and mask
        image = Image.open(DATA_DIR / row["path"]).convert("RGB")
        mask = Image.open(DATA_DIR / row["path_segmentation"]).convert("L")

        # Augmentation: a new random draw on every call
        if self.transforms is not None:
            image = np.array(image)
            mask = np.array(mask)
            augmented = self.transforms(image=image, mask=mask)
            image = Image.fromarray(augmented["image"])
            mask = Image.fromarray(augmented["mask"])

        # Resize
        image = image.resize(self.image_size, Image.Resampling.BILINEAR)

        mask = mask.resize(self.image_size, Image.Resampling.NEAREST)

        # Convert image to numpy
        image = np.array(image).astype(np.float32) / 255.0

        # Normalize image
        image = ((image - self.mean) / self.std).astype(np.float32)

        # Convert mask to binary
        mask = np.array(mask).astype(np.float32)
        mask = (mask > 127).astype(np.float32)

        # Convert to PyTorch tensors
        image = torch.from_numpy(image).float().permute(2, 0, 1)
        mask = torch.from_numpy(mask).float().unsqueeze(0)

        return image, mask


def seed_augmentation(transforms, seed):
    """Seed an albumentations pipeline reproducibly.

    Use this instead of `A.Compose(..., seed=...)`. In albumentations 2.0.8 the
    `seed` argument gives every transform its own generator started from the
    same seed, so all transforms make identical random draws (e.g. horizontal
    and vertical flip always happen together). Here all transforms share one
    random stream, so their draws are independent.
    """
    transforms.set_random_state(np.random.default_rng(seed), random.Random(seed))


def seed_worker(worker_id):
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
    df_train, df_val, df_test, batch_size=8, image_size=(512, 384), num_workers=0, train_transforms=None, pin_memory=False
):
    """Create the train, validation and test loaders.

    num_workers: background processes that load and augment batches while the
        GPU trains (0 = load in the main process).
    pin_memory: put batches in page-locked memory for faster copies to the GPU.
    """

    train_dataset = ISICDataset(df_train, image_size, transforms=train_transforms)
    val_dataset = ISICDataset(df_val, image_size)
    test_dataset = ISICDataset(df_test, image_size)

    loader_options = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        worker_init_fn=seed_worker if num_workers > 0 else None,
        # Keep the workers alive between epochs; starting processes is slow on Windows
        persistent_workers=num_workers > 0,
    )

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_options)

    val_loader = DataLoader(val_dataset, shuffle=False, **loader_options)

    # The test set is used once, so its workers need not stay alive
    test_loader = DataLoader(test_dataset, shuffle=False, **{**loader_options, "persistent_workers": False})

    return train_loader, val_loader, test_loader


def load_data(df, batch_size=8, image_size=(512, 384), num_workers=0, shuffle=True):

    dataset = BinClassificationDataset(df, image_size)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

    return loader
