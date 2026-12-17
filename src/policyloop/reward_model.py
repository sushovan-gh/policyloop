"""Cross-fitted reward and step-wise Q-function models for Doubly Robust OPE."""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from policyloop.schema import Policy, Trajectory

ModelKind = Literal["ridge", "gbr", "mlp"]


def _build_regressor(kind: ModelKind, seed: int) -> object:
    if kind == "ridge":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if kind == "gbr":
        return HistGradientBoostingRegressor(
            max_depth=4,
            max_iter=80,
            learning_rate=0.08,
            min_samples_leaf=15,
            random_state=seed,
        )
    if kind == "mlp":
        return make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(32, 16),
                max_iter=200,
                early_stopping=False,
                random_state=seed,
            ),
        )
    raise ValueError(f"Unsupported model kind: {kind}")


class CrossFittedRewardModel:
    """K-fold cross-fitted contextual reward estimator q_hat(x, a).

    Cross-fitting (Chernozhukov et al., 2018) ensures that the nuisance estimate
    q_hat^{(-k)}(x_i, a) evaluated on sample i is trained strictly without sample i,
    eliminating in-sample overfitting bias in Doubly Robust estimation.
    """

    def __init__(
        self,
        num_actions: int,
        kind: ModelKind = "ridge",
        n_splits: int = 5,
        seed: int = 42,
    ) -> None:
        self.num_actions = num_actions
        self.kind = kind
        self.n_splits = n_splits
        self.seed = seed
        self._full_models: dict[int, object | float] = {}
        self._global_mean: float = 0.0

    def _fit_per_action(
        self,
        X: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
        fold_seed: int,
    ) -> dict[int, object | float]:
        global_mean = float(np.mean(rewards)) if rewards.size > 0 else 0.0
        models: dict[int, object | float] = {}
        for a in range(self.num_actions):
            mask = actions == a
            n_a = int(np.sum(mask))
            if n_a < 5:
                models[a] = float(np.mean(rewards[mask])) if n_a > 0 else global_mean
            else:
                reg = _build_regressor(self.kind, seed=fold_seed + a)
                reg.fit(X[mask], rewards[mask])
                models[a] = reg
        return models

    def _predict_matrix(self, models: dict[int, object | float], X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        q_mat = np.zeros((n, self.num_actions), dtype=np.float64)
        for a in range(self.num_actions):
            m = models[a]
            if isinstance(m, (int, float)):
                q_mat[:, a] = float(m)
            else:
                q_mat[:, a] = np.asarray(m.predict(X), dtype=np.float64)
        return q_mat

    def fit_predict_oof(
        self,
        X: np.ndarray,
        actions: np.ndarray,
        rewards: np.ndarray,
    ) -> np.ndarray:
        """Fit K-fold cross-fitted models and return out-of-fold Q matrix of shape (N, K)."""
        X = np.asarray(X, dtype=np.float64)
        actions = np.asarray(actions, dtype=np.int64)
        rewards = np.asarray(rewards, dtype=np.float64)
        n = X.shape[0]
        self._global_mean = float(np.mean(rewards)) if n > 0 else 0.0

        effective_splits = min(self.n_splits, max(2, n // 10))
        if n < 10:
            self._full_models = self._fit_per_action(X, actions, rewards, self.seed)
            return self._predict_matrix(self._full_models, X)

        kf = KFold(n_splits=effective_splits, shuffle=True, random_state=self.seed)
        q_oof = np.zeros((n, self.num_actions), dtype=np.float64)

        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X)):
            fold_models = self._fit_per_action(
                X[train_idx],
                actions[train_idx],
                rewards[train_idx],
                fold_seed=self.seed + 100 * fold_idx,
            )
            q_oof[val_idx] = self._predict_matrix(fold_models, X[val_idx])

        self._full_models = self._fit_per_action(X, actions, rewards, self.seed + 999)
        return q_oof

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict Q(x, a) matrix for new contexts using the full-data model."""
        if not self._full_models:
            raise RuntimeError("CrossFittedRewardModel must be fitted before calling predict()")
        return self._predict_matrix(self._full_models, np.asarray(X, dtype=np.float64))


class CrossFittedStepQModel:
    """Trajectory-level K-fold cross-fitted Fitted Q-Evaluation (FQE) for multi-step DR.

    For each fold, fits step-indexed Q_t(s_t, a_t) backward from t = H-1 down to 0
    using target y_{i,t} = r_{i,t} + gamma * sum_a pi_e(a | s_{i,t+1}) Q_{t+1}(s_{i,t+1}, a),
    producing leakage-free out-of-fold Q_t(s_{i,t}, .) predictions for Step-DR.
    """

    def __init__(
        self,
        num_actions: int,
        kind: ModelKind = "ridge",
        n_splits: int = 5,
        seed: int = 42,
    ) -> None:
        self.num_actions = num_actions
        self.kind = kind
        self.n_splits = n_splits
        self.seed = seed

    def _fit_backward_fqe(
        self,
        trajectories: Sequence[Trajectory],
        candidate_policy: Policy,
        max_horizon: int,
        fold_seed: int,
    ) -> list[dict[int, object | float]]:
        step_models: list[dict[int, object | float]] = [{} for _ in range(max_horizon)]

        for t in range(max_horizon - 1, -1, -1):
            active = [traj for traj in trajectories if t < traj.horizon]
            if not active:
                step_models[t] = {a: 0.0 for a in range(self.num_actions)}
                continue

            X_t = np.asarray([traj.steps[t].context for traj in active], dtype=np.float64)
            a_t = np.asarray([traj.steps[t].action for traj in active], dtype=np.int64)
            y_t = np.asarray([traj.steps[t].reward for traj in active], dtype=np.float64)

            # Vectorized Bellman backup for trajectories with a next step t + 1
            next_indices = [idx for idx, traj in enumerate(active) if t + 1 < traj.horizon]
            if next_indices:
                X_next = np.asarray([active[idx].steps[t + 1].context for idx in next_indices], dtype=np.float64)
                next_probs = np.asarray(
                    [
                        active[idx].steps[t + 1].candidate_action_probs
                        if active[idx].steps[t + 1].candidate_action_probs is not None
                        else candidate_policy.action_probs(X_next[j])
                        for j, idx in enumerate(next_indices)
                    ],
                    dtype=np.float64,
                )
                next_q = self._predict_step(step_models[t + 1], X_next)
                next_v = np.sum(next_probs * next_q, axis=1)
                discounts = np.asarray([active[idx].discount for idx in next_indices], dtype=np.float64)
                y_t[next_indices] += discounts * next_v

            global_mean = float(np.mean(y_t))
            models_t: dict[int, object | float] = {}
            for a in range(self.num_actions):
                mask = a_t == a
                n_a = int(np.sum(mask))
                if n_a < 5:
                    models_t[a] = float(np.mean(y_t[mask])) if n_a > 0 else global_mean
                else:
                    reg = _build_regressor(self.kind, seed=fold_seed + 31 * t + a)
                    reg.fit(X_t[mask], y_t[mask])
                    models_t[a] = reg
            step_models[t] = models_t

        return step_models

    def _predict_step(self, models_t: dict[int, object | float], X: np.ndarray) -> np.ndarray:
        n = X.shape[0]
        q_mat = np.zeros((n, self.num_actions), dtype=np.float64)
        for a in range(self.num_actions):
            m = models_t.get(a, 0.0)
            if isinstance(m, (int, float)):
                q_mat[:, a] = float(m)
            else:
                q_mat[:, a] = np.asarray(m.predict(X), dtype=np.float64)
        return q_mat

    def _predict_trajectories_batch(
        self,
        step_models: list[dict[int, object | float]],
        trajectories: Sequence[Trajectory],
        target_indices: Sequence[int],
        oof_q: list[np.ndarray],
        max_horizon: int,
    ) -> None:
        for t in range(max_horizon):
            active_ids = [int(i) for i in target_indices if t < trajectories[int(i)].horizon]
            if not active_ids:
                continue
            X_val = np.asarray([trajectories[i].steps[t].context for i in active_ids], dtype=np.float64)
            q_preds = self._predict_step(step_models[t], X_val)
            for j, traj_idx in enumerate(active_ids):
                oof_q[traj_idx][t] = q_preds[j]

    def fit_predict_oof(
        self,
        trajectories: Sequence[Trajectory],
        candidate_policy: Policy,
    ) -> list[np.ndarray]:
        """Return list of out-of-fold Q_t arrays (each shape (H_i, num_actions)) per trajectory."""
        n = len(trajectories)
        max_horizon = max(t.horizon for t in trajectories)
        oof_q: list[np.ndarray] = [
            np.zeros((traj.horizon, self.num_actions), dtype=np.float64) for traj in trajectories
        ]

        effective_splits = min(self.n_splits, max(2, n // 10))
        if n < 10:
            models = self._fit_backward_fqe(trajectories, candidate_policy, max_horizon, self.seed)
            self._predict_trajectories_batch(models, trajectories, list(range(n)), oof_q, max_horizon)
            return oof_q

        kf = KFold(n_splits=effective_splits, shuffle=True, random_state=self.seed)
        indices = np.arange(n)
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(indices)):
            train_trajs = [trajectories[int(i)] for i in train_idx]
            models = self._fit_backward_fqe(
                train_trajs,
                candidate_policy,
                max_horizon=max_horizon,
                fold_seed=self.seed + 100 * fold_idx,
            )
            self._predict_trajectories_batch(models, trajectories, val_idx.tolist(), oof_q, max_horizon)

        return oof_q
