"""Shared utilities for seeding, robust image I/O, hashing, and system logging."""

from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path
from typing import Tuple

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageOps

from src.config import (
    CHECKPOINTS,
    DATA_PROCESSED_ORIG,
    DATA_PROCESSED_SEG,
    DATA_SPLITS,
    EMBEDDINGS,
    MASK_DIR,
    METRICS,
    MODELS_DIR,
    PLOTS,
    PREDICTIONS,
)


def seed_everything(seed: int = 42) -> None:
    """Set reproducible seeds across Python, NumPy, and PyTorch."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def ensure_project_dirs() -> None:
    """Create all required output directories if missing."""
    for d in [
        DATA_PROCESSED_ORIG,
        DATA_PROCESSED_SEG,
        DATA_SPLITS,
        MASK_DIR,
        MASK_DIR / "masks",
        MASK_DIR / "overlays",
        MASK_DIR / "segmented",
        MODELS_DIR,
        CHECKPOINTS,
        PLOTS,
        METRICS,
        PREDICTIONS,
        EMBEDDINGS,
    ]:
        Path(d).mkdir(parents=True, exist_ok=True)


def list_class_folders(data_dir: str | Path) -> list[str]:
    """Return sorted class subdirectory names under ``data_dir``."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Dataset folder not found: {data_dir}")
    return sorted(p.name for p in data_dir.iterdir() if p.is_dir())


def load_image_rgb(path: str | Path) -> Image.Image:
    """Load an image as an EXIF-corrected RGB PIL Image, falling back to OpenCV for WebP."""
    path = Path(path)
    try:
        with Image.open(path) as img:
            img = ImageOps.exif_transpose(img)
            return img.convert("RGB")
    except Exception:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"Unable to decode image file: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)


def verify_image_file(path: str | Path) -> Tuple[bool, int, int, str]:
    """Validate image readability and return ``(is_valid, width, height, error_msg)``."""
    try:
        im = load_image_rgb(path)
        w, h = im.size
        if w <= 0 or h <= 0:
            return False, 0, 0, "Zero dimension"
        return True, w, h, ""
    except Exception as exc:
        return False, 0, 0, str(exc)


def compute_md5(path: str | Path) -> str:
    """Compute MD5 hex digest of raw file bytes."""
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def compute_phash(img: Image.Image) -> str:
    """Compute perceptual hash (pHash) string for an RGB PIL image."""
    return str(imagehash.phash(img))


def compute_phash_pair(img: Image.Image) -> Tuple[imagehash.ImageHash, imagehash.ImageHash]:
    """Return normal and horizontally-flipped perceptual hashes."""
    return (
        imagehash.phash(img),
        imagehash.phash(img.transpose(Image.FLIP_LEFT_RIGHT)),
    )


def get_device():
    """Return best available PyTorch device (CUDA GPU if available, else CPU)."""
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
