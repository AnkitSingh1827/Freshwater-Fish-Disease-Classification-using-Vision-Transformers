"""GPU-aware AMP training, validation, checkpoint resuming, and benchmarking."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from src.config import METRICS, PLOTS, SEED
from src.metrics import compute_classification_metrics
from src.models import count_parameters, create_transformer, get_checkpoint_dir
from src.utils import seed_everything


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    warmup_epochs: int,
    max_epochs: int,
) -> LambdaLR:
    """Create a linear-warmup followed by cosine-decay epoch LR scheduler."""

    def lr_lambda(epoch: int) -> float:
        if epoch < warmup_epochs:
            return float(epoch + 1) / float(max(1, warmup_epochs))
        progress = float(epoch - warmup_epochs) / float(max(1, max_epochs - warmup_epochs))
        return max(1e-2, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


@torch.no_grad()
def evaluate_model(
    model: nn.Module,
    loader,
    device: torch.device,
    class_names: Sequence[str],
    criterion: Optional[nn.Module] = None,
    tta_eval: bool = True,
) -> Tuple[Dict, np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Evaluate model on a DataLoader with optional 2-view horizontal-flip TTA."""
    model.eval()
    all_probs: List[np.ndarray] = []
    all_preds: List[np.ndarray] = []
    all_targets: List[np.ndarray] = []
    total_loss = 0.0
    total_samples = 0
    use_amp = device.type == "cuda"

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            logits = model(images)
            if criterion is not None:
                loss = criterion(logits, targets)
                total_loss += float(loss.item()) * images.size(0)
            probs = torch.softmax(logits.float(), dim=1)
            if tta_eval:
                logits_flip = model(torch.flip(images, dims=[3]))
                probs = 0.5 * (probs + torch.softmax(logits_flip.float(), dim=1))
        preds = probs.argmax(dim=1)

        all_probs.append(probs.cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_targets.append(targets.cpu().numpy())
        total_samples += images.size(0)

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    ms_per_img = (elapsed / max(total_samples, 1)) * 1000.0

    y_prob = np.concatenate(all_probs, axis=0)
    y_pred = np.concatenate(all_preds, axis=0)
    y_true = np.concatenate(all_targets, axis=0)
    metrics = compute_classification_metrics(y_true, y_pred, class_names=class_names, y_prob=y_prob)
    avg_loss = total_loss / max(total_samples, 1) if criterion is not None else 0.0
    return metrics, y_true, y_pred, y_prob, avg_loss, ms_per_img


def train_transformer(
    model_key: str,
    loaders: Dict,
    class_names: Sequence[str],
    device: torch.device,
    variant: str = "original",
    max_epochs: int = 100,
    patience: int = 8,
    warmup_epochs: int = 5,
    lr: float = 8e-5,
    weight_decay: float = 2e-2,
    grad_accum_steps: int = 2,
    max_grad_norm: float = 1.0,
    label_smoothing: float = 0.08,
    mixup_prob: float = 0.40,
    mixup_alpha: float = 0.20,
    drop_path_rate: float = 0.12,
    tta_eval: bool = True,
    class_weights: Optional[torch.Tensor] = None,
    resume: bool = True,
) -> Tuple[Dict, pd.DataFrame]:
    """Train a Vision Transformer with MixUp, Label Smoothing, DropPath, AMP, warmup+cosine LR, and early stopping."""
    seed_everything(SEED)
    rng = np.random.default_rng(SEED)
    num_classes = len(class_names)
    ckpt_dir = get_checkpoint_dir(model_key, variant=variant)
    best_ckpt_path = ckpt_dir / "best_model.pt"
    last_ckpt_path = ckpt_dir / "last_checkpoint.pt"
    history_csv = METRICS / f"{model_key}_{variant}_history.csv"
    summary_json = METRICS / f"{model_key}_{variant}_summary.json"

    model = create_transformer(
        model_key, num_classes=num_classes, pretrained=True, drop_path_rate=drop_path_rate
    ).to(device)
    total_params, trainable_params = count_parameters(model)

    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device) if class_weights is not None else None,
        label_smoothing=label_smoothing,
    )
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = build_warmup_cosine_scheduler(optimizer, warmup_epochs=warmup_epochs, max_epochs=max_epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    start_epoch = 1
    best_val_f1 = -1.0
    best_epoch = 0
    no_improve_epochs = 0
    history: List[Dict] = []

    if resume and last_ckpt_path.exists():
        ckpt = torch.load(last_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if use_amp and "scaler_state_dict" in ckpt:
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_f1 = float(ckpt["best_val_f1"])
        best_epoch = int(ckpt["best_epoch"])
        no_improve_epochs = int(ckpt["no_improve_epochs"])
        history = list(ckpt.get("history", []))
        print(f"[{model_key}/{variant}] Resumed from epoch {start_epoch - 1} (best val macro-F1={best_val_f1:.4f})")
        if no_improve_epochs >= patience or start_epoch > max_epochs:
            for row in history:
                mark = " *" if int(row["epoch"]) == int(best_epoch) else ""
                print(
                    f"Epoch {int(row['epoch']):03d}/{max_epochs} | "
                    f"tr_loss={row['train_loss']:.4f} tr_acc={row['train_acc']:.4f} | "
                    f"val_loss={row['val_loss']:.4f} val_acc={row['val_acc']:.4f} "
                    f"val_F1={row['val_macro_f1']:.4f} | lr={row['lr']:.2e} | "
                    f"{row['epoch_time_sec']:.1f}s{mark}"
                )
            print(
                f"Early stopping already reached at epoch {start_epoch - 1} "
                f"(no macro-F1 improvement for {patience} consecutive epochs)."
            )

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    train_start_wall = time.perf_counter()
    prev_elapsed = sum(h.get("epoch_time_sec", 0.0) for h in history)

    if no_improve_epochs < patience and start_epoch <= max_epochs:
        for epoch in range(start_epoch, max_epochs + 1):
            ep_t0 = time.perf_counter()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            train_loss_sum = 0.0
            train_correct = 0
            train_total = 0

            num_batches = len(loaders["train"])
            for step, (images, targets) in enumerate(loaders["train"], start=1):
                images = images.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)

                use_mix = mixup_prob > 0.0 and rng.random() < mixup_prob and images.size(0) > 1
                with torch.amp.autocast("cuda", enabled=use_amp):
                    if use_mix:
                        lam = float(rng.beta(mixup_alpha, mixup_alpha))
                        perm = torch.randperm(images.size(0), device=device)
                        mixed_imgs = lam * images + (1.0 - lam) * images[perm]
                        logits = model(mixed_imgs)
                        loss_raw = lam * criterion(logits, targets) + (1.0 - lam) * criterion(logits, targets[perm])
                    else:
                        logits = model(images)
                        loss_raw = criterion(logits, targets)
                    loss = loss_raw / grad_accum_steps

                scaler.scale(loss).backward()

                if step % grad_accum_steps == 0 or step == num_batches:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)

                bs = images.size(0)
                train_loss_sum += float(loss_raw.item()) * bs
                train_correct += int((logits.argmax(dim=1) == targets).sum().item())
                train_total += bs

            current_lr = optimizer.param_groups[0]["lr"]
            scheduler.step()

            train_loss = train_loss_sum / max(train_total, 1)
            train_acc = train_correct / max(train_total, 1)

            val_metrics, _, _, _, val_loss, val_ms_img = evaluate_model(
                model, loaders["val"], device, class_names, criterion=criterion, tta_eval=tta_eval
            )
            ep_time = time.perf_counter() - ep_t0
            peak_vram_mb = (
                torch.cuda.max_memory_allocated() / 1e6 if device.type == "cuda" else 0.0
            )

            row = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_acc": train_acc,
                "val_acc": val_metrics["accuracy"],
                "val_precision": val_metrics["macro_precision"],
                "val_recall": val_metrics["macro_recall"],
                "val_macro_f1": val_metrics["macro_f1"],
                "val_weighted_f1": val_metrics["weighted_f1"],
                "val_roc_auc": val_metrics["macro_roc_auc"],
                "lr": current_lr,
                "epoch_time_sec": ep_time,
                "peak_vram_mb": peak_vram_mb,
            }
            history.append(row)

            improved = val_metrics["macro_f1"] > best_val_f1 + 1e-5
            if improved:
                best_val_f1 = val_metrics["macro_f1"]
                best_epoch = epoch
                no_improve_epochs = 0
                torch.save(
                    {
                        "model_key": model_key,
                        "variant": variant,
                        "epoch": epoch,
                        "class_names": list(class_names),
                        "val_metrics": val_metrics,
                        "model_state_dict": model.state_dict(),
                    },
                    best_ckpt_path,
                )
            else:
                no_improve_epochs += 1

            torch.save(
                {
                    "epoch": epoch,
                    "best_val_f1": best_val_f1,
                    "best_epoch": best_epoch,
                    "no_improve_epochs": no_improve_epochs,
                    "history": history,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(),
                    "scaler_state_dict": scaler.state_dict(),
                },
                last_ckpt_path,
            )

            mark = " *" if improved else ""
            print(
                f"Epoch {epoch:03d}/{max_epochs} | "
                f"tr_loss={train_loss:.4f} tr_acc={train_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_metrics['accuracy']:.4f} "
                f"val_F1={val_metrics['macro_f1']:.4f} | lr={current_lr:.2e} | "
                f"{ep_time:.1f}s{mark}"
            )

            if no_improve_epochs >= patience:
                print(
                    f"Early stopping triggered at epoch {epoch} "
                    f"(no macro-F1 improvement for {patience} consecutive epochs)."
                )
                break

    total_train_time = prev_elapsed + (time.perf_counter() - train_start_wall)

    # Load best checkpoint for final validation verification
    best_ckpt = torch.load(best_ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["model_state_dict"])
    best_val_metrics, y_true, y_pred, y_prob, best_val_loss, val_ms_img = evaluate_model(
        model, loaders["val"], device, class_names, criterion=criterion, tta_eval=tta_eval
    )

    history_df = pd.DataFrame(history)
    history_df.to_csv(history_csv, index=False)

    summary = {
        "model_key": model_key,
        "variant": variant,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "epochs_completed": int(history_df["epoch"].max()) if len(history_df) else 0,
        "best_epoch": int(best_epoch),
        "total_train_time_sec": float(total_train_time),
        "val_inference_ms_per_img": float(val_ms_img),
        "peak_vram_mb": float(history_df["peak_vram_mb"].max()) if len(history_df) else 0.0,
        "best_val_loss": float(best_val_loss),
        "val_metrics": best_val_metrics,
        "best_checkpoint": str(best_ckpt_path),
    }
    with open(summary_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary, history_df
