"""Binary Grey Wolf Optimization (BGWO) for transformer feature selection."""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.metrics import compute_classification_metrics, stratified_kfold_indices


def ridge_multiclass_cv_macro_f1(
    X: np.ndarray,
    y: np.ndarray,
    mask: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    class_names: Sequence[str],
    reg_lambda: float = 10.0,
) -> float:
    """Fast deterministic inner-CV macro-F1 using closed-form L2-regularized one-hot Ridge."""
    cols = np.where(mask)[0]
    if len(cols) == 0:
        return 0.0
    X_sub = X[:, cols].astype(np.float64)
    num_classes = len(class_names)
    Y_onehot = np.eye(num_classes, dtype=np.float64)[y]

    f1_scores: List[float] = []
    for tr_idx, va_idx in folds:
        X_tr, X_va = X_sub[tr_idx], X_sub[va_idx]
        Y_tr, y_va = Y_onehot[tr_idx], y[va_idx]
        n_tr, d = X_tr.shape

        # Use primal when d <= n_tr and dual kernel trick otherwise
        if d <= n_tr:
            A = X_tr.T @ X_tr + reg_lambda * np.eye(d, dtype=np.float64)
            W = np.linalg.solve(A, X_tr.T @ Y_tr)
            scores = X_va @ W
        else:
            K = X_tr @ X_tr.T + reg_lambda * np.eye(n_tr, dtype=np.float64)
            alpha = np.linalg.solve(K, Y_tr)
            scores = (X_va @ X_tr.T) @ alpha

        preds = scores.argmax(axis=1)
        m = compute_classification_metrics(y_va, preds, class_names=class_names)
        f1_scores.append(m["macro_f1"])

    return float(np.mean(f1_scores))


class BinaryGWO:
    """Binary Grey Wolf Optimizer maximizing inner-CV macro-F1 with sparsity penalty."""

    def __init__(
        self,
        n_features: int,
        pop_size: int = 16,
        max_iter: int = 25,
        alpha_penalty: float = 0.02,
        transfer: str = "sigmoid",
        min_features: int = 8,
        seed: int = 42,
    ) -> None:
        self.n_features = n_features
        self.pop_size = pop_size
        self.max_iter = max_iter
        self.alpha_penalty = alpha_penalty
        self.transfer = transfer
        self.min_features = min_features
        self.rng = np.random.default_rng(seed)

    def _transfer_prob(self, x: np.ndarray) -> np.ndarray:
        if self.transfer == "v_shaped":
            return np.abs(np.tanh(x))
        # Default S-shaped sigmoid transfer function
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))

    def _enforce_nonempty(self, mask: np.ndarray) -> np.ndarray:
        if mask.sum() < self.min_features:
            zeros = np.where(mask == 0)[0]
            need = min(self.min_features - int(mask.sum()), len(zeros))
            if need > 0:
                chosen = self.rng.choice(zeros, size=need, replace=False)
                mask[chosen] = 1
        return mask

    def optimize(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        class_names: Sequence[str],
        n_cv_splits: int = 3,
        reg_lambda: float = 10.0,
    ) -> Dict:
        """Run BGWO strictly on training data using inner stratified CV."""
        folds = stratified_kfold_indices(y_train, n_splits=n_cv_splits, seed=42)

        # Initialize binary wolf population with varying sparsity
        wolves = (self.rng.random((self.pop_size, self.n_features)) < 0.5).astype(np.int8)
        for i in range(self.pop_size):
            wolves[i] = self._enforce_nonempty(wolves[i])

        def evaluate_wolf(mask: np.ndarray) -> Tuple[float, float]:
            cv_f1 = ridge_multiclass_cv_macro_f1(
                X_train, y_train, mask, folds, class_names, reg_lambda=reg_lambda
            )
            feat_ratio = float(mask.sum()) / float(self.n_features)
            fitness = cv_f1 - self.alpha_penalty * feat_ratio
            return fitness, cv_f1

        alpha_pos = wolves[0].copy()
        alpha_fit, alpha_f1 = -1e9, 0.0
        beta_pos = wolves[0].copy()
        beta_fit = -1e9
        delta_pos = wolves[0].copy()
        delta_fit = -1e9

        history: List[Dict] = []

        # Initial evaluation
        for i in range(self.pop_size):
            fit, f1 = evaluate_wolf(wolves[i])
            if fit > alpha_fit:
                delta_fit, delta_pos = beta_fit, beta_pos.copy()
                beta_fit, beta_pos = alpha_fit, alpha_pos.copy()
                alpha_fit, alpha_f1, alpha_pos = fit, f1, wolves[i].copy()
            elif fit > beta_fit:
                delta_fit, delta_pos = beta_fit, beta_pos.copy()
                beta_fit, beta_pos = fit, wolves[i].copy()
            elif fit > delta_fit:
                delta_fit, delta_pos = fit, wolves[i].copy()

        history.append(
            {
                "iteration": 0,
                "alpha_fitness": float(alpha_fit),
                "alpha_cv_macro_f1": float(alpha_f1),
                "n_selected": int(alpha_pos.sum()),
                "reduction_pct": float(100.0 * (1.0 - alpha_pos.sum() / self.n_features)),
            }
        )

        # Main optimization loop
        for it in range(1, self.max_iter + 1):
            a = 2.0 * (1.0 - it / float(self.max_iter))

            for i in range(self.pop_size):
                r1 = self.rng.random(self.n_features)
                r2 = self.rng.random(self.n_features)
                A1 = 2.0 * a * r1 - a
                C1 = 2.0 * r2
                D_alpha = np.abs(C1 * alpha_pos - wolves[i])
                step_alpha = self._transfer_prob(A1 * D_alpha)
                X1 = ((alpha_pos + (self.rng.random(self.n_features) < step_alpha)) >= 1).astype(np.float64)
                # Standard BGWO stochastic binary position update around alpha/beta/delta
                bstep_a = (self.rng.random(self.n_features) < step_alpha).astype(np.int8)
                X1 = np.where((alpha_pos + bstep_a) >= 1, 1, 0) & (
                    np.where(self.rng.random(self.n_features) < 0.5, alpha_pos, (alpha_pos ^ bstep_a))
                )

                r1 = self.rng.random(self.n_features)
                r2 = self.rng.random(self.n_features)
                A2 = 2.0 * a * r1 - a
                C2 = 2.0 * r2
                D_beta = np.abs(C2 * beta_pos - wolves[i])
                step_beta = self._transfer_prob(A2 * D_beta)
                bstep_b = (self.rng.random(self.n_features) < step_beta).astype(np.int8)
                X2 = np.where(self.rng.random(self.n_features) < 0.5, beta_pos, (beta_pos ^ bstep_b))

                r1 = self.rng.random(self.n_features)
                r2 = self.rng.random(self.n_features)
                A3 = 2.0 * a * r1 - a
                C3 = 2.0 * r2
                D_delta = np.abs(C3 * delta_pos - wolves[i])
                step_delta = self._transfer_prob(A3 * D_delta)
                bstep_d = (self.rng.random(self.n_features) < step_delta).astype(np.int8)
                X3 = np.where(self.rng.random(self.n_features) < 0.5, delta_pos, (delta_pos ^ bstep_d))

                # Crossover aggregation (weighted toward alpha, beta, delta)
                continuous_vote = (0.45 * X1 + 0.30 * X2 + 0.25 * X3)
                prob_one = self._transfer_prob((continuous_vote - 0.5) * 4.0)
                new_mask = (self.rng.random(self.n_features) < prob_one).astype(np.int8)
                wolves[i] = self._enforce_nonempty(new_mask)

            for i in range(self.pop_size):
                fit, f1 = evaluate_wolf(wolves[i])
                if fit > alpha_fit:
                    delta_fit, delta_pos = beta_fit, beta_pos.copy()
                    beta_fit, beta_pos = alpha_fit, alpha_pos.copy()
                    alpha_fit, alpha_f1, alpha_pos = fit, f1, wolves[i].copy()
                elif fit > beta_fit:
                    delta_fit, delta_pos = beta_fit, beta_pos.copy()
                    beta_fit, beta_pos = fit, wolves[i].copy()
                elif fit > delta_fit:
                    delta_fit, delta_pos = fit, wolves[i].copy()

            history.append(
                {
                    "iteration": it,
                    "alpha_fitness": float(alpha_fit),
                    "alpha_cv_macro_f1": float(alpha_f1),
                    "n_selected": int(alpha_pos.sum()),
                    "reduction_pct": float(100.0 * (1.0 - alpha_pos.sum() / self.n_features)),
                }
            )

        selected_indices = np.where(alpha_pos == 1)[0]
        return {
            "best_mask": alpha_pos.astype(np.int8),
            "selected_indices": selected_indices,
            "best_fitness": float(alpha_fit),
            "best_cv_macro_f1": float(alpha_f1),
            "n_selected": int(len(selected_indices)),
            "n_total": int(self.n_features),
            "reduction_pct": float(100.0 * (1.0 - len(selected_indices) / self.n_features)),
            "history": history,
        }
