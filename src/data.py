"""PyTorch Dataset, deterministic/training transforms, and DataLoader builders."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.config import IMAGE_SIZE, IMAGENET_MEAN, IMAGENET_STD, PROJECT_ROOT, SEED
from src.utils import load_image_rgb


def get_transforms(image_size: int = IMAGE_SIZE) -> Tuple[transforms.Compose, transforms.Compose]:
    """Return ``(train_transform, eval_transform)`` with domain-robust augmentation & ImageNet normalization."""
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.70, 1.0), ratio=(0.88, 1.12)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02),
            transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.25),
            transforms.RandomAdjustSharpness(sharpness_factor=2.2, p=0.35),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            transforms.RandomErasing(p=0.15, scale=(0.02, 0.12)),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


class FishDiseaseDataset(Dataset):
    """Dataset reading image paths and integer labels from a split CSV DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        transform=None,
        path_col: str = "processed_path",
        fallback_col: str = "raw_path",
        root_dir: Path = PROJECT_ROOT,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.transform = transform
        self.path_col = path_col if path_col in self.df.columns else fallback_col
        self.fallback_col = fallback_col
        self.root_dir = Path(root_dir)

    def __len__(self) -> int:
        return len(self.df)

    def _resolve_path(self, raw_val: str) -> Path:
        p = Path(raw_val)
        return p if p.is_absolute() else self.root_dir / p

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        img_path = self._resolve_path(str(row[self.path_col]))
        if not img_path.exists() and self.fallback_col in self.df.columns:
            img_path = self._resolve_path(str(row[self.fallback_col]))
        img = load_image_rgb(img_path)
        if self.transform is not None:
            img = self.transform(img)
        label = int(row["label_idx"])
        return img, label


def build_dataloaders(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: Optional[pd.DataFrame] = None,
    batch_size: int = 16,
    image_size: int = IMAGE_SIZE,
    path_col: str = "processed_path",
    num_workers: int = 0,
) -> Dict[str, DataLoader]:
    """Create reproducible train, val, and optional test DataLoaders."""
    train_tf, eval_tf = get_transforms(image_size=image_size)
    g = torch.Generator()
    g.manual_seed(SEED)

    train_ds = FishDiseaseDataset(train_df, transform=train_tf, path_col=path_col)
    val_ds = FishDiseaseDataset(val_df, transform=eval_tf, path_col=path_col)

    loaders = {
        "train": DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            generator=g,
        ),
        "val": DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        ),
    }
    if test_df is not None:
        test_ds = FishDiseaseDataset(test_df, transform=eval_tf, path_col=path_col)
        loaders["test"] = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
        )
    return loaders
