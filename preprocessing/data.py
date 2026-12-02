import numpy as np
import torch

from PIL import Image
from torch.utils.data import Dataset, DataLoader
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

import albumentations as A
import random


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
    def __init__(self, df, image_size=(512, 384), transforms=None, mult_trans_n=10):

        self.df = df.reset_index(drop=True)
        self.image_size = image_size

        # ImageNet normalization
        self.mean = np.array([0.485, 0.456, 0.406])
        self.std = np.array([0.229, 0.224, 0.225])

        # Augmentation
        self.transforms = transforms
        if self.transforms is None:
            self.transforms_0 = 1
            self.transforms_1 = 0
            self.transforms_more = 0
        else:
            self.transforms_0 = [c for c in transforms if len(c) == 0]
            self.transforms_1 = [c for c in transforms if len(c) == 1]
            self.transforms_more = [c for c in transforms if len(c) > 1]
        self.mult_trans_n = mult_trans_n

    def __len__(self):
        if self.transforms is None:
            return len(self.df)
        return len(self.df) * (len(self.transforms_0) + len(self.transforms_1) + self.mult_trans_n)

    def __getitem__(self, idx):
        len_transforms = len(self.transforms_0) + len(self.transforms_1) + self.mult_trans_n
        image_idx = idx // len_transforms
        combination_idx = idx % len_transforms

        row = self.df.iloc[image_idx]

        # Load image and mask
        image = Image.open(DATA_DIR / row["path"]).convert("RGB")
        mask = Image.open(DATA_DIR / row["path_segmentation"]).convert("L")

        # Augmentation
        if self.transforms is not None:
            rng = random.Random(image_idx)
            transforms = self.transforms_0 + self.transforms_1 + rng.sample(self.transforms_more, k=self.mult_trans_n)
            selected_transforms = transforms[combination_idx]

            transform = A.Compose(list(selected_transforms))

            image = np.array(image)
            mask = np.array(mask)
            augmented = transform(image=image, mask=mask)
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


def create_dataloaders(
    df_train, df_val, df_test, batch_size=8, image_size=(512, 384), num_workers=0, train_transforms=None, mult_trans_n=10
):

    train_dataset = ISICDataset(df_train, image_size, transforms=train_transforms, mult_trans_n=10)
    val_dataset = ISICDataset(df_val, image_size)
    test_dataset = ISICDataset(df_test, image_size)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader


def load_data(df, batch_size=8, image_size=(512, 384), num_workers=0, shuffle=True):

    dataset = BinClassificationDataset(df, image_size)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

    return loader
