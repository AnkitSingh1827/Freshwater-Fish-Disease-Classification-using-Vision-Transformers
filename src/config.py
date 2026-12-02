"""Centralized project configuration and directory paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "dataset" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "dataset" / "processed"
DATA_PROCESSED_ORIG = DATA_PROCESSED / "original"
DATA_PROCESSED_SEG = DATA_PROCESSED / "segmented"
DATA_SPLITS = PROJECT_ROOT / "dataset" / "splits"
MASK_DIR = PROJECT_ROOT / "dataset" / "segmentation_masks"
MODELS_DIR = PROJECT_ROOT / "models"

RESULTS = PROJECT_ROOT / "results"
CHECKPOINTS = RESULTS / "checkpoints"
PLOTS = RESULTS / "plots"
METRICS = RESULTS / "metrics"
PREDICTIONS = RESULTS / "predictions"
EMBEDDINGS = RESULTS / "embeddings"

IMAGE_SIZE = 224
SEED = 42
TRAIN_RATIO = 0.85
VAL_RATIO = 0.15
TEST_RATIO = 0.15  # Preserved for legacy reference; official Test/ holds 700 held-out samples

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

MODEL_REGISTRY = {
    "vit_b16": {
        "display_name": "ViT-B/16",
        "timm_name": "vit_base_patch16_224",
        "batch_size": 16,
        "grad_accum": 2,
        "lr": 8e-5,
        "weight_decay": 2e-2,
    },
    "swin_tiny": {
        "display_name": "Swin-Tiny",
        "timm_name": "swin_tiny_patch4_window7_224",
        "batch_size": 16,
        "grad_accum": 2,
        "lr": 8e-5,
        "weight_decay": 2e-2,
    },
    "deit_small": {
        "display_name": "DeiT-Small",
        "timm_name": "deit_small_patch16_224",
        "batch_size": 16,
        "grad_accum": 2,
        "lr": 8e-5,
        "weight_decay": 2e-2,
    },
}
