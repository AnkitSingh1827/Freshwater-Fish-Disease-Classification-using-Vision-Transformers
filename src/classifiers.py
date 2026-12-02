"""Optimized tabular classifiers for BGWO-selected transformer embeddings."""

from __future__ import annotations

import copy
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import SEED
from src.metrics import compute_classification_metrics
from src.utils import seed_everything


class RegularizedMLP(nn.Module):
    """Regularized Multi-Layer Perceptron with BatchNorm, GELU, and Dropout."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dims: Tuple[int, int] = (256, 128),
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dims[0], hidden_dims[1]),
            nn.BatchNorm1d(hidden_dims[1]),
            nn.GELU(),
            nn.Dropout(dropout * 0.75),
            nn.Linear(hidden_dims[1], num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LinearLogisticHead(nn.Module):
    """Regularized multinomial logistic classifier on standardized features."""

    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.drop(x))


def train_tabular_torch_model(
    model_builder,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    class_names: Sequence[str],
    device: torch.device,
    lr: float = 1e-3,
    weight_decay: float = 1e-2,
    max_epochs: int = 120,
    patience: int = 15,
    batch_size: int = 64,
    label_smoothing: float = 0.05,
    seed: int = SEED,
) -> Tuple[nn.Module, Dict, List[Dict]]:
    """Train a PyTorch tabular classifier with validation macro-F1 early stopping."""
    seed_everything(seed)
    model = model_builder().to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)

    tr_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    g = torch.Generator()
    g.manual_seed(seed)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, generator=g, drop_last=False)

    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)

    best_f1 = -1.0
    best_state = copy.deepcopy(model.state_dict())
    best_metrics: Dict = {}
    no_improve = 0
    history: List[Dict] = []

    for epoch in range(1, max_epochs + 1):
        model.train()
        tr_loss = 0.0
        for xb, yb in tr_loader:
            if xb.size(0) == 1:
                continue  # Avoid BatchNorm1d error on singleton tail batch
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * xb.size(0)
        scheduler.step()

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_t)
            val_probs = torch.softmax(val_logits, dim=1).cpu().numpy()
            val_preds = val_probs.argmax(axis=1)
        val_m = compute_classification_metrics(y_val, val_preds, class_names=class_names, y_prob=val_probs)
        history.append(
            {
                "epoch": epoch,
                "train_loss": tr_loss / max(len(X_train), 1),
                "val_acc": val_m["accuracy"],
                "val_macro_f1": val_m["macro_f1"],
            }
        )

        if val_m["macro_f1"] > best_f1 + 1e-5:
            best_f1 = val_m["macro_f1"]
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = val_m
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, best_metrics, history


class DecisionStumpTree:
    """Fast vectorized CART Decision Tree for pure-NumPy Random Subspace / Bagged Ensemble."""

    def __init__(self, max_depth: int = 5, min_samples_split: int = 6, max_features: Optional[int] = None, rng=None):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.max_features = max_features
        self.rng = rng or np.random.default_rng(SEED)
        self.tree_ = None
        self.n_classes_ = 0

    def _gini(self, counts: np.ndarray, total: int) -> float:
        if total == 0:
            return 0.0
        p = counts / total
        return 1.0 - float(np.sum(p * p))

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int):
        counts = np.bincount(y, minlength=self.n_classes_)
        probs = counts / max(len(y), 1)
        if depth >= self.max_depth or len(y) < self.min_samples_split or np.sum(counts > 0) <= 1:
            return {"leaf": True, "probs": probs}

        n_samples, n_feats = X.shape
        k_feats = self.max_features or max(1, int(np.sqrt(n_feats)))
        feat_idx = self.rng.choice(n_feats, size=min(k_feats, n_feats), replace=False)

        best_gain = 0.0
        best_feat = None
        best_thr = None
        parent_gini = self._gini(counts, n_samples)

        for f in feat_idx:
            col = X[:, f]
            qs = np.unique(np.quantile(col, np.linspace(0.1, 0.9, 9)))
            for thr in qs:
                left_mask = col <= thr
                n_l = int(left_mask.sum())
                n_r = n_samples - n_l
                if n_l < 2 or n_r < 2:
                    continue
                c_l = np.bincount(y[left_mask], minlength=self.n_classes_)
                c_r = counts - c_l
                gini_split = (n_l / n_samples) * self._gini(c_l, n_l) + (n_r / n_samples) * self._gini(c_r, n_r)
                gain = parent_gini - gini_split
                if gain > best_gain:
                    best_gain = gain
                    best_feat = int(f)
                    best_thr = float(thr)

        if best_feat is None:
            return {"leaf": True, "probs": probs}

        left_mask = X[:, best_feat] <= best_thr
        return {
            "leaf": False,
            "feat": best_feat,
            "thr": best_thr,
            "left": self._build(X[left_mask], y[left_mask], depth + 1),
            "right": self._build(X[~left_mask], y[~left_mask], depth + 1),
        }

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int) -> "DecisionStumpTree":
        self.n_classes_ = n_classes
        self.tree_ = self._build(X, y, 0)
        return self

    def _pred_row(self, x: np.ndarray, node: Dict) -> np.ndarray:
        while not node["leaf"]:
            node = node["left"] if x[node["feat"]] <= node["thr"] else node["right"]
        return node["probs"]

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.vstack([self._pred_row(row, self.tree_) for row in X])


class RandomForestNP:
    """Pure-NumPy Random Forest ensemble fallback when C-extension tree libraries are blocked."""

    def __init__(self, n_estimators: int = 80, max_depth: int = 6, min_samples_split: int = 5, seed: int = SEED):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.seed = seed
        self.trees: List[DecisionStumpTree] = []
        self.n_classes_ = 0

    def fit(self, X: np.ndarray, y: np.ndarray, n_classes: int) -> "RandomForestNP":
        rng = np.random.default_rng(self.seed)
        self.n_classes_ = n_classes
        self.trees = []
        n = len(X)
        for i in range(self.n_estimators):
            idx = rng.integers(0, n, size=n)
            tree = DecisionStumpTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                rng=np.random.default_rng(self.seed + i + 1),
            )
            tree.fit(X[idx], y[idx], n_classes=n_classes)
            self.trees.append(tree)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        probs = np.mean([t.predict_proba(X) for t in self.trees], axis=0)
        return probs

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X).argmax(axis=1)
