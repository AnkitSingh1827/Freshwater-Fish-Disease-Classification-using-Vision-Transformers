"""Pure NumPy/SciPy evaluation metrics, group-aware splitting, and feature transforms."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


def confusion_matrix_np(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> np.ndarray:
    """Compute ``(num_classes, num_classes)`` confusion matrix."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    return cm


def _binary_roc_auc(y_binary: np.ndarray, y_score: np.ndarray) -> float:
    """Exact ROC-AUC using average-rank Wilcoxon-Mann-Whitney formulation."""
    pos = y_binary == 1
    n_pos = int(pos.sum())
    n_neg = int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty_like(sorted_scores, dtype=np.float64)
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i
        while j + 1 < n and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[i : j + 1] = avg_rank
        i = j + 1
    orig_ranks = np.empty_like(ranks)
    orig_ranks[order] = ranks
    pos_rank_sum = orig_ranks[pos].sum()
    return float((pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def compute_classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str],
    y_prob: Optional[np.ndarray] = None,
) -> Dict:
    """Compute comprehensive multi-class metrics without external C-extension dependencies."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    num_classes = len(class_names)
    cm = confusion_matrix_np(y_true, y_pred, num_classes)

    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    support = cm.sum(axis=1).astype(np.int64)

    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(tp),
        where=(precision + recall) > 0,
    )

    accuracy = float((y_true == y_pred).mean()) if len(y_true) > 0 else 0.0
    macro_precision = float(precision.mean())
    macro_recall = float(recall.mean())
    macro_f1 = float(f1.mean())
    total_sup = support.sum()
    weighted_f1 = float((f1 * support).sum() / total_sup) if total_sup > 0 else 0.0

    per_class = {}
    roc_aucs = []
    for idx, name in enumerate(class_names):
        auc_val = float("nan")
        if y_prob is not None and y_prob.shape[1] == num_classes:
            auc_val = _binary_roc_auc((y_true == idx).astype(np.int64), y_prob[:, idx])
            if not np.isnan(auc_val):
                roc_aucs.append(auc_val)
        per_class[name] = {
            "precision": float(precision[idx]),
            "recall": float(recall[idx]),
            "f1": float(f1[idx]),
            "support": int(support[idx]),
            "roc_auc": auc_val,
        }

    macro_roc_auc = float(np.mean(roc_aucs)) if roc_aucs else float("nan")

    return {
        "accuracy": accuracy,
        "macro_precision": macro_precision,
        "macro_recall": macro_recall,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "macro_roc_auc": macro_roc_auc,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def format_classification_report(metrics: Dict, class_names: Sequence[str]) -> str:
    """Format a readable multi-class classification report table."""
    lines = [
        f"{'Class':<38} {'Precision':>10} {'Recall':>10} {'F1-Score':>10} {'ROC-AUC':>10} {'Support':>8}",
        "-" * 92,
    ]
    for name in class_names:
        m = metrics["per_class"][name]
        auc_str = f"{m['roc_auc']:.4f}" if not np.isnan(m["roc_auc"]) else "   N/A"
        lines.append(
            f"{name:<38} {m['precision']:>10.4f} {m['recall']:>10.4f} {m['f1']:>10.4f} {auc_str:>10} {m['support']:>8d}"
        )
    lines.append("-" * 92)
    auc_m = f"{metrics['macro_roc_auc']:.4f}" if not np.isnan(metrics["macro_roc_auc"]) else "   N/A"
    tot = sum(metrics["per_class"][c]["support"] for c in class_names)
    lines.append(f"{'Accuracy':<38} {'':>10} {'':>10} {metrics['accuracy']:>10.4f} {'':>10} {tot:>8d}")
    lines.append(
        f"{'Macro Avg':<38} {metrics['macro_precision']:>10.4f} {metrics['macro_recall']:>10.4f} {metrics['macro_f1']:>10.4f} {auc_m:>10} {tot:>8d}"
    )
    lines.append(
        f"{'Weighted Avg':<38} {'':>10} {'':>10} {metrics['weighted_f1']:>10.4f} {'':>10} {tot:>8d}"
    )
    return "\n".join(lines)


def stratified_group_split(
    labels: Sequence[int],
    groups: Sequence[int],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic stratified group-aware train/val split keeping each group intact."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups)
    num_classes = int(labels.max()) + 1

    group_to_indices: Dict[int, List[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        group_to_indices[int(g)].append(idx)

    # Sort groups by size descending (tie-break randomly) to assign multi-item groups cleanly
    group_ids = list(group_to_indices.keys())
    rng.shuffle(group_ids)
    group_ids.sort(key=lambda g: len(group_to_indices[g]), reverse=True)

    target_val_per_class = np.bincount(labels, minlength=num_classes) * val_ratio
    val_counts = np.zeros(num_classes, dtype=np.float64)
    train_idx: List[int] = []
    val_idx: List[int] = []

    for g in group_ids:
        idxs = group_to_indices[g]
        g_counts = np.bincount(labels[idxs], minlength=num_classes)
        # Check if adding this group moves val closer to target_val_per_class
        err_add = np.abs((val_counts + g_counts) - target_val_per_class).sum()
        err_skip = np.abs(val_counts - target_val_per_class).sum()
        if err_add < err_skip:
            val_idx.extend(idxs)
            val_counts += g_counts
        else:
            train_idx.extend(idxs)

    return np.sort(np.asarray(train_idx, dtype=np.int64)), np.sort(np.asarray(val_idx, dtype=np.int64))


def stratified_kfold_indices(
    labels: Sequence[int], n_splits: int = 3, seed: int = 42
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Deterministic stratified K-fold splitter returning ``[(train_idx, val_idx), ...]``."""
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=np.int64)
    folds: List[List[int]] = [[] for _ in range(n_splits)]

    for cls in np.unique(labels):
        cls_idx = np.where(labels == cls)[0].copy()
        rng.shuffle(cls_idx)
        for i, idx in enumerate(cls_idx):
            folds[i % n_splits].append(int(idx))

    all_idx = np.arange(len(labels))
    splits = []
    for k in range(n_splits):
        val_idx = np.sort(np.asarray(folds[k], dtype=np.int64))
        mask = np.ones(len(labels), dtype=bool)
        mask[val_idx] = False
        train_idx = all_idx[mask]
        splits.append((train_idx, val_idx))
    return splits


class StandardScalerNP:
    """Zero-mean, unit-variance feature scaler fitted strictly on training features."""

    def __init__(self, eps: float = 1e-8) -> None:
        self.eps = eps
        self.mean_: Optional[np.ndarray] = None
        self.scale_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "StandardScalerNP":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale_ = np.where(std < self.eps, 1.0, std)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.scale_ is None:
            raise RuntimeError("Scaler must be fitted before transform().")
        return ((np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)

    def to_dict(self) -> Dict:
        return {"mean": self.mean_.tolist(), "scale": self.scale_.tolist(), "eps": self.eps}

    @classmethod
    def from_dict(cls, d: Dict) -> "StandardScalerNP":
        obj = cls(eps=float(d.get("eps", 1e-8)))
        obj.mean_ = np.asarray(d["mean"], dtype=np.float64)
        obj.scale_ = np.asarray(d["scale"], dtype=np.float64)
        return obj


class PCANP:
    """SVD-based Principal Component Analysis fitted strictly on training data."""

    def __init__(self, n_components: int = 2) -> None:
        self.n_components = n_components
        self.mean_: Optional[np.ndarray] = None
        self.components_: Optional[np.ndarray] = None
        self.explained_variance_ratio_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray) -> "PCANP":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        _, s, vt = np.linalg.svd(Xc, full_matrices=False)
        self.components_ = vt[: self.n_components]
        var = (s ** 2) / max(len(X) - 1, 1)
        total_var = var.sum() if var.sum() > 0 else 1.0
        self.explained_variance_ratio_ = var[: self.n_components] / total_var
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.mean_ is None or self.components_ is None:
            raise RuntimeError("PCA must be fitted before transform().")
        Xc = np.asarray(X, dtype=np.float64) - self.mean_
        return (Xc @ self.components_.T).astype(np.float32)

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
