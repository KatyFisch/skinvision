from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

# Data for the classification notebooks. The segmentation data lives in the
# skinvision.segmentation package (src/skinvision/segmentation/data.py).
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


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


def load_data(df, batch_size=8, image_size=(512, 384), num_workers=0, shuffle=True):

    dataset = BinClassificationDataset(df, image_size)

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers)

    return loader
