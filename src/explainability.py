"""Explainability utilities: Attention Rollout and Grad-CAM for ViT, Swin, and DeiT."""

from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def compute_attention_rollout(
    model: nn.Module,
    input_tensor: torch.Tensor,
    discard_ratio: float = 0.0,
) -> np.ndarray:
    """Compute Attention Rollout heatmap for ViT-B/16 or DeiT-Small without modifying weights."""
    attentions: List[torch.Tensor] = []
    handles = []
    orig_fused: List[Tuple[nn.Module, bool]] = []

    # Temporarily disable fused attention so q@k softmax weights are observable
    for mod in model.modules():
        if hasattr(mod, "fused_attn") and hasattr(mod, "qkv"):
            orig_fused.append((mod, bool(mod.fused_attn)))
            mod.fused_attn = False
            if hasattr(mod, "attn_drop"):
                def _hook(_m, _inp, out):
                    attentions.append(out.detach().cpu())
                handles.append(mod.attn_drop.register_forward_hook(_hook))

    try:
        model.eval()
        with torch.no_grad():
            logits = model(input_tensor)
    finally:
        for h in handles:
            h.remove()
        for mod, prev in orig_fused:
            mod.fused_attn = prev

    if not attentions:
        raise RuntimeError("No attention maps captured; check model architecture.")

    result = torch.eye(attentions[0].size(-1))
    for attn in attentions:
        # attn shape: [1, heads, tokens, tokens]
        a = attn[0].mean(dim=0)
        if discard_ratio > 0:
            flat = a.view(-1)
            _, idxs = flat.topk(int(flat.numel() * discard_ratio), largest=False)
            flat[idxs] = 0
        I = torch.eye(a.size(-1))
        a = (a + I) / 2.0
        a = a / a.sum(dim=-1, keepdim=True)
        result = a @ result

    # Row 0 (CLS token) to patch tokens
    mask = result[0, 1:]
    grid = int(math.sqrt(mask.numel()))
    mask = mask.reshape(grid, grid).numpy()
    mask = (mask - mask.min()) / (mask.max() - mask.min() + 1e-8)
    return mask


def compute_transformer_gradcam(
    model: nn.Module,
    model_key: str,
    input_tensor: torch.Tensor,
    target_class: Optional[int] = None,
) -> Tuple[np.ndarray, int, float]:
    """Compute Grad-CAM saliency map for ViT-B/16, Swin-Tiny, or DeiT-Small."""
    activations: List[torch.Tensor] = []
    gradients: List[torch.Tensor] = []

    if model_key in ("vit_b16", "deit_small"):
        target_layer = model.blocks[-1].norm1
    elif model_key == "swin_tiny":
        target_layer = model.layers[-1].blocks[-1].norm1
    else:
        raise ValueError(f"Unsupported model_key: {model_key}")

    def fwd_hook(_m, _inp, out):
        activations.append(out)
        out.retain_grad()

    handle = target_layer.register_forward_hook(fwd_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        probs = torch.softmax(logits.detach(), dim=1)
        pred_cls = int(probs.argmax(dim=1).item())
        cls_idx = pred_cls if target_class is None else int(target_class)
        conf = float(probs[0, pred_cls].item())

        score = logits[0, cls_idx]
        score.backward()
        act = activations[0].detach()[0]
        grad = activations[0].grad.detach()[0]
    finally:
        handle.remove()

    if model_key in ("vit_b16", "deit_small"):
        # Drop CLS token: [197, C] -> [196, C] -> [14, 14, C]
        act_p = act[1:, :]
        grad_p = grad[1:, :]
        g_size = int(math.sqrt(act_p.shape[0]))
        act_2d = act_p.reshape(g_size, g_size, -1).permute(2, 0, 1)
        grad_2d = grad_p.reshape(g_size, g_size, -1).permute(2, 0, 1)
    else:
        # Swin-Tiny output may be [H, W, C] or [H*W, C]
        if act.ndim == 3:
            act_2d = act.permute(2, 0, 1)
            grad_2d = grad.permute(2, 0, 1)
        else:
            g_size = int(math.sqrt(act.shape[0]))
            act_2d = act.reshape(g_size, g_size, -1).permute(2, 0, 1)
            grad_2d = grad.reshape(g_size, g_size, -1).permute(2, 0, 1)

    weights = grad_2d.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * act_2d).sum(dim=0)).cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, pred_cls, conf


def compute_transformer_gradcam_pp(
    model: nn.Module,
    model_key: str,
    input_tensor: torch.Tensor,
    target_class: Optional[int] = None,
) -> Tuple[np.ndarray, int, float]:
    """Compute Grad-CAM++ saliency map for ViT, Swin, DeiT, or FinalFishDiseaseGWOClassifier."""
    activations: List[torch.Tensor] = []
    backbone = getattr(model, "backbone", model)

    if model_key in ("vit_b16", "deit_small"):
        target_layer = backbone.blocks[-1].norm1
    elif model_key == "swin_tiny":
        target_layer = backbone.layers[-1].blocks[-1].norm1
    else:
        raise ValueError(f"Unsupported model_key: {model_key}")

    def fwd_hook(_m, _inp, out):
        activations.append(out)
        out.retain_grad()

    handle = target_layer.register_forward_hook(fwd_hook)
    try:
        model.eval()
        model.zero_grad(set_to_none=True)
        logits = model(input_tensor)
        probs = torch.softmax(logits.detach(), dim=1)
        pred_cls = int(probs.argmax(dim=1).item())
        cls_idx = pred_cls if target_class is None else int(target_class)
        conf = float(probs[0, pred_cls].item())

        score = logits[0, cls_idx]
        score.backward()
        act = activations[0].detach()[0]
        grad = activations[0].grad.detach()[0]
    finally:
        handle.remove()

    if model_key in ("vit_b16", "deit_small"):
        act_p = act[1:, :]
        grad_p = grad[1:, :]
        g_size = int(math.sqrt(act_p.shape[0]))
        act_2d = act_p.reshape(g_size, g_size, -1).permute(2, 0, 1)
        grad_2d = grad_p.reshape(g_size, g_size, -1).permute(2, 0, 1)
    else:
        if act.ndim == 3:
            act_2d = act.permute(2, 0, 1)
            grad_2d = grad.permute(2, 0, 1)
        else:
            g_size = int(math.sqrt(act.shape[0]))
            act_2d = act.reshape(g_size, g_size, -1).permute(2, 0, 1)
            grad_2d = grad.reshape(g_size, g_size, -1).permute(2, 0, 1)

    # Grad-CAM++ closed-form pixel-wise importance weights (Chattopadhay et al., 2018)
    grad_1 = grad_2d
    grad_2 = grad_1 * grad_1
    grad_3 = grad_2 * grad_1
    global_sum = (act_2d * grad_3).sum(dim=(1, 2), keepdim=True)
    denom = 2.0 * grad_2 + global_sum
    denom = torch.where(denom != 0.0, denom, torch.ones_like(denom) * 1e-8)
    alpha = grad_2 / denom
    weights = (alpha * torch.relu(grad_1)).sum(dim=(1, 2), keepdim=True)

    cam = torch.relu((weights * act_2d).sum(dim=0)).cpu().numpy()
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam, pred_cls, conf


def overlay_heatmap(rgb_uint8: np.ndarray, heatmap_2d: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    """Resize heatmap to match ``rgb_uint8`` and blend JET colormap overlay."""
    h, w = rgb_uint8.shape[:2]
    hm_resized = cv2.resize(heatmap_2d.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    hm_uint8 = np.uint8(np.clip(hm_resized, 0.0, 1.0) * 255)
    color_bgr = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_JET)
    color_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)
    blended = (1.0 - alpha) * rgb_uint8.astype(np.float32) + alpha * color_rgb.astype(np.float32)
    return np.uint8(np.clip(blended, 0, 255))
