"""Transformer model factory, penultimate feature extraction, and checkpoint helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import timm
import torch
import torch.nn as nn

from src.config import CHECKPOINTS, MODEL_REGISTRY


def create_transformer(
    model_key: str,
    num_classes: int,
    pretrained: bool = True,
    drop_path_rate: float = 0.12,
) -> nn.Module:
    """Instantiate a supported Vision Transformer backbone with ``num_classes`` head."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_key '{model_key}'. Choose from {list(MODEL_REGISTRY)}.")
    cfg = MODEL_REGISTRY[model_key]
    model = timm.create_model(
        cfg["timm_name"],
        pretrained=pretrained,
        num_classes=num_classes,
        drop_path_rate=drop_path_rate if pretrained else 0.0,
    )
    return model


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return ``(total_params, trainable_params)``."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@torch.no_grad()
def extract_penultimate_features(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Extract pooled penultimate embeddings before the final classification linear layer."""
    feats = model.forward_features(x)
    pooled = model.forward_head(feats, pre_logits=True)
    return pooled


def get_checkpoint_dir(model_key: str, variant: str = "original") -> Path:
    """Return checkpoint directory for a model and image variant."""
    d = CHECKPOINTS / f"{model_key}_{variant}"
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_best_checkpoint(
    model_key: str,
    num_classes: int,
    device: torch.device,
    variant: str = "original",
) -> Tuple[nn.Module, Dict]:
    """Load best saved checkpoint weights and metadata for ``model_key``."""
    ckpt_path = get_checkpoint_dir(model_key, variant=variant) / "best_model.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = create_transformer(model_key, num_classes=num_classes, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


class FinalFishDiseaseGWOClassifier(nn.Module):
    """Unified end-to-end model: Transformer Backbone -> BGWO Mask -> Scaler -> Optimized Head."""

    def __init__(
        self,
        backbone: nn.Module,
        bgwo_mask,
        scaler_mean,
        scaler_scale,
        classifier_head: nn.Module,
        model_key: str,
        class_names: list[str],
    ) -> None:
        super().__init__()
        import numpy as np

        self.backbone = backbone
        self.classifier_head = classifier_head
        self.model_key = model_key
        self.class_names = list(class_names)

        mask_t = torch.as_tensor(np.asarray(bgwo_mask, dtype=bool), dtype=torch.bool)
        mean_t = torch.as_tensor(np.asarray(scaler_mean, dtype=np.float32), dtype=torch.float32)
        scale_t = torch.as_tensor(np.asarray(scaler_scale, dtype=np.float32), dtype=torch.float32)
        self.register_buffer("bgwo_mask", mask_t)
        self.register_buffer("scaler_mean", mean_t)
        self.register_buffer("scaler_scale", scale_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.forward_features(x)
        pooled = self.backbone.forward_head(feats, pre_logits=True)
        selected = pooled[:, self.bgwo_mask]
        scaled = (selected - self.scaler_mean) / self.scaler_scale
        return self.classifier_head(scaled)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor, tta: bool = True, multi_res: bool = False) -> torch.Tensor:
        import torch.nn.functional as F

        p = torch.softmax(self.forward(x).float(), dim=1)
        if not tta:
            return p
        views = [p, torch.softmax(self.forward(torch.flip(x, dims=[3])).float(), dim=1)]
        if multi_res:
            h, w = x.shape[-2:]
            x_ds = F.interpolate(
                F.interpolate(x, size=(144, 144), mode="bilinear", align_corners=False),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            views.append(torch.softmax(self.forward(x_ds).float(), dim=1))
            views.append(torch.softmax(self.forward(torch.flip(x_ds, dims=[3])).float(), dim=1))
        return torch.stack(views, dim=0).mean(dim=0)


class EnsembleFishDiseaseGWOClassifier(nn.Module):
    """End-to-end ensemble combining BGWO-optimized primary model + auxiliary transformers."""

    def __init__(
        self,
        gwo_model: FinalFishDiseaseGWOClassifier,
        aux_models: Dict[str, nn.Module],
        weights: list[float],
    ) -> None:
        super().__init__()
        self.gwo_model = gwo_model
        self.backbone = gwo_model.backbone  # Expose primary backbone for Grad-CAM++
        self.aux_keys = list(aux_models.keys())
        self.aux_modules = nn.ModuleDict(aux_models)
        self.model_key = gwo_model.model_key
        self.class_names = gwo_model.class_names
        w_t = torch.tensor(weights, dtype=torch.float32)
        w_t = w_t / w_t.sum()
        self.register_buffer("weights", w_t)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        probs = self.weights[0] * torch.softmax(self.gwo_model(x).float(), dim=1)
        for idx, k in enumerate(self.aux_keys, start=1):
            probs = probs + self.weights[idx] * torch.softmax(self.aux_modules[k](x).float(), dim=1)
        return torch.log(torch.clamp(probs, min=1e-7))

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor, tta: bool = True, multi_res: bool = False) -> torch.Tensor:
        import torch.nn.functional as F

        p = torch.softmax(self.forward(x).float(), dim=1)
        if not tta:
            return p
        views = [p, torch.softmax(self.forward(torch.flip(x, dims=[3])).float(), dim=1)]
        if multi_res:
            h, w = x.shape[-2:]
            x_ds = F.interpolate(
                F.interpolate(x, size=(144, 144), mode="bilinear", align_corners=False),
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            views.append(torch.softmax(self.forward(x_ds).float(), dim=1))
            views.append(torch.softmax(self.forward(torch.flip(x_ds, dims=[3])).float(), dim=1))
        return torch.stack(views, dim=0).mean(dim=0)


def save_final_end_to_end_model(
    final_model: nn.Module,
    save_paths: list[Path],
    metadata: Dict,
) -> None:
    """Save complete self-contained final model checkpoint (weights + BGWO mask + scaler + config)."""
    gwo_sub = getattr(final_model, "gwo_model", final_model)
    payload = {
        "is_ensemble": isinstance(final_model, EnsembleFishDiseaseGWOClassifier),
        "model_key": final_model.model_key,
        "aux_keys": getattr(final_model, "aux_keys", []),
        "weights": final_model.weights.detach().cpu().tolist() if hasattr(final_model, "weights") else [1.0],
        "class_names": final_model.class_names,
        "num_classes": len(final_model.class_names),
        "in_features_selected": int(gwo_sub.bgwo_mask.sum().item()),
        "in_features_total": int(gwo_sub.bgwo_mask.numel()),
        "state_dict": final_model.state_dict(),
        "metadata": metadata,
    }
    for sp in save_paths:
        sp = Path(sp)
        sp.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, sp)


def load_final_end_to_end_model(
    ckpt_path: Path,
    device: torch.device,
) -> Tuple[nn.Module, Dict]:
    """Reconstruct and load the complete end-to-end final classifier or ensemble."""
    from src.classifiers import LinearLogisticHead, RegularizedMLP

    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    meta = payload["metadata"]
    num_classes = int(payload["num_classes"])
    in_sel = int(payload["in_features_selected"])
    in_tot = int(payload["in_features_total"])

    backbone = create_transformer(payload["model_key"], num_classes=num_classes, pretrained=False, drop_path_rate=0.0)
    clf_family = meta["classifier_family"]
    clf_cfg = meta["classifier_config"]
    if clf_family == "RegularizedMLP":
        head = RegularizedMLP(in_sel, num_classes, hidden_dims=tuple(clf_cfg["hidden"]), dropout=clf_cfg["drop"])
    else:
        head = LinearLogisticHead(in_sel, num_classes, dropout=clf_cfg.get("drop", 0.25))

    gwo_model = FinalFishDiseaseGWOClassifier(
        backbone=backbone,
        bgwo_mask=[True] * in_sel + [False] * (in_tot - in_sel),
        scaler_mean=[0.0] * in_sel,
        scaler_scale=[1.0] * in_sel,
        classifier_head=head,
        model_key=payload["model_key"],
        class_names=payload["class_names"],
    )
    if payload.get("is_ensemble", False):
        aux_models = {
            k: create_transformer(k, num_classes=num_classes, pretrained=False, drop_path_rate=0.0)
            for k in payload.get("aux_keys", [])
        }
        model: nn.Module = EnsembleFishDiseaseGWOClassifier(
            gwo_model=gwo_model,
            aux_models=aux_models,
            weights=payload.get("weights", [1.0]),
        )
    else:
        model = gwo_model
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload
