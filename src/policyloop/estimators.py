"""Off-Policy Evaluation (OPE) estimators for contextual RAG and multi-step agent trajectories."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

from policyloop.reward_model import CrossFittedRewardModel, CrossFittedStepQModel, ModelKind
from policyloop.schema import Policy, Trajectory
from policyloop.uncertainty import (
    WeightDiagnostics,
    asymptotic_ci,
    bootstrap_ci,
    compute_weight_diagnostics,
    snips_asymptotic_ci,
)

CIMethod = Literal["asymptotic", "percentile", "bca"]


@dataclass
class EstimateResult:
    """Result of an off-policy value estimator with uncertainty and weight diagnostics."""

    estimator: str
    value: float
    std_error: float
    ci_low: float
    ci_high: float
    alpha: float
    n_samples: int
    diagnostics: WeightDiagnostics
    per_sample_estimates: np.ndarray
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def ess(self) -> float:
        return self.diagnostics.ess

    @property
    def ess_ratio(self) -> float:
        return self.diagnostics.ess_ratio

    @property
    def max_weight(self) -> float:
        return self.diagnostics.max_weight

    @property
    def overlap_violation_rate(self) -> float:
        return self.diagnostics.overlap_violation_rate

    @property
    def pareto_k(self) -> float | None:
        return self.diagnostics.pareto_k

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "estimator": self.estimator,
            "value": self.value,
            "std_error": self.std_error,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "alpha": self.alpha,
            "n_samples": self.n_samples,
            "diagnostics": self.diagnostics.to_dict(),
            "metadata": self.metadata,
        }


def _extract_contextual_arrays(
    trajectories: Sequence[Trajectory],
    candidate_policy: Policy | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Extract (X, actions, rewards, logging_probs, cand_probs, cand_action_probs_mat)."""
    if not trajectories:
        raise ValueError("trajectories must be non-empty")

    X_list: list[np.ndarray] = []
    actions: list[int] = []
    rewards: list[float] = []
    log_probs: list[float] = []
    cand_probs: list[float] = []
    full_probs_list: list[np.ndarray] = []
    has_full_probs = True

    for traj in trajectories:
        step = traj.steps[0]
        x = step.context_array()
        X_list.append(x)
        actions.append(step.action)
        rewards.append(traj.total_reward)
        log_probs.append(step.logging_prob)

        if candidate_policy is not None:
            probs = candidate_policy.action_probs(x)
            cand_probs.append(float(probs[step.action]))
            full_probs_list.append(probs)
        else:
            if step.candidate_prob is None:
                raise ValueError(
                    "candidate_policy is None and DecisionStep.candidate_prob is not populated"
                )
            cand_probs.append(float(step.candidate_prob))
            if step.candidate_action_probs is not None:
                full_probs_list.append(np.asarray(step.candidate_action_probs, dtype=np.float64))
            else:
                has_full_probs = False

    X = np.vstack(X_list)
    full_mat = np.vstack(full_probs_list) if has_full_probs and full_probs_list else None
    return (
        X,
        np.asarray(actions, dtype=np.int64),
        np.asarray(rewards, dtype=np.float64),
        np.asarray(log_probs, dtype=np.float64),
        np.asarray(cand_probs, dtype=np.float64),
        full_mat,
    )


def _compute_ci(
    scores: np.ndarray,
    alpha: float,
    ci_method: CIMethod,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float, float, float]:
    if ci_method == "asymptotic":
        return asymptotic_ci(scores, alpha=alpha)
    return bootstrap_ci(scores, alpha=alpha, n_bootstrap=n_bootstrap, method=ci_method, seed=seed)


def direct_method(
    trajectories: Sequence[Trajectory],
    candidate_policy: Policy | None = None,
    reward_model: CrossFittedRewardModel | None = None,
    model_kind: ModelKind = "ridge",
    n_splits: int = 5,
    alpha: float = 0.05,
    ci_method: CIMethod = "asymptotic",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> EstimateResult:
    """Direct Method (DM) estimator using cross-fitted reward model q_hat(x, a)."""
    X, actions, rewards, log_probs, cand_probs, full_probs = _extract_contextual_arrays(
        trajectories, candidate_policy
    )
    if full_probs is None:
        raise ValueError("Direct Method requires candidate_policy or candidate_action_probs on steps")
    num_actions = full_probs.shape[1]
    rm = reward_model or CrossFittedRewardModel(
        num_actions=num_actions, kind=model_kind, n_splits=n_splits, seed=seed
    )
    q_oof = rm.fit_predict_oof(X, actions, rewards)
    v_hat = np.sum(full_probs * q_oof, axis=1)

    weights = cand_probs / log_probs
    diag = compute_weight_diagnostics(weights, logging_probs=log_probs, candidate_probs=cand_probs)
    val, se, lo, hi = _compute_ci(v_hat, alpha=alpha, ci_method=ci_method, n_bootstrap=n_bootstrap, seed=seed)
    return EstimateResult(
        estimator="dm",
        value=val,
        std_error=se,
        ci_low=lo,
        ci_high=hi,
        alpha=alpha,
        n_samples=len(trajectories),
        diagnostics=diag,
        per_sample_estimates=v_hat,
        metadata={"model_kind": rm.kind, "n_splits": rm.n_splits},
    )


def ips(
    trajectories: Sequence[Trajectory],
    candidate_policy: Policy | None = None,
    alpha: float = 0.05,
    ci_method: CIMethod = "asymptotic",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> EstimateResult:
    """Horvitz-Thompson Inverse Propensity Scoring (IPS) estimator."""
    _, _, rewards, log_probs, cand_probs, _ = _extract_contextual_arrays(
        trajectories, candidate_policy
    )
    weights = cand_probs / log_probs
    scores = weights * rewards
    diag = compute_weight_diagnostics(weights, logging_probs=log_probs, candidate_probs=cand_probs)
    val, se, lo, hi = _compute_ci(scores, alpha=alpha, ci_method=ci_method, n_bootstrap=n_bootstrap, seed=seed)
    return EstimateResult(
        estimator="ips",
        value=val,
        std_error=se,
        ci_low=lo,
        ci_high=hi,
        alpha=alpha,
        n_samples=len(trajectories),
        diagnostics=diag,
        per_sample_estimates=scores,
    )


def snips(
    trajectories: Sequence[Trajectory],
    candidate_policy: Policy | None = None,
    alpha: float = 0.05,
    ci_method: CIMethod = "asymptotic",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> EstimateResult:
    """Self-Normalized / Weighted IPS (SNIPS / WIPS) estimator (Swaminathan & Joachims, 2015)."""
    _, _, rewards, log_probs, cand_probs, _ = _extract_contextual_arrays(
        trajectories, candidate_policy
    )
    weights = cand_probs / log_probs
    diag = compute_weight_diagnostics(weights, logging_probs=log_probs, candidate_probs=cand_probs)
    sum_w = float(np.sum(weights))
    n = len(trajectories)
    est = float(np.sum(weights * rewards) / sum_w) if sum_w > 0.0 else 0.0

    # First-order influence-function scores (mean == est, sample SE matches delta method)
    if sum_w > 0.0:
        influence_scores = est + (n / sum_w) * weights * (rewards - est)
    else:
        influence_scores = np.zeros(n, dtype=np.float64)

    if ci_method == "asymptotic":
        val, se, lo, hi = snips_asymptotic_ci(weights, rewards, alpha=alpha)
    else:
        val, se, lo, hi = bootstrap_ci(
            influence_scores, alpha=alpha, n_bootstrap=n_bootstrap, method=ci_method, seed=seed
        )
        val = est

    return EstimateResult(
        estimator="snips",
        value=val,
        std_error=se,
        ci_low=lo,
        ci_high=hi,
        alpha=alpha,
        n_samples=n,
        diagnostics=diag,
        per_sample_estimates=influence_scores,
        metadata={"weight_sum_ratio": float(sum_w / n) if n > 0 else 0.0},
    )


def clipped_ips(
    trajectories: Sequence[Trajectory],
    candidate_policy: Policy | None = None,
    clip_max: float = 10.0,
    alpha: float = 0.05,
    ci_method: CIMethod = "asymptotic",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> EstimateResult:
    """Clipped / Truncated IPS (cIPS) capping importance weights at clip_max (Ionides, 2008)."""
    if clip_max <= 0.0:
        raise ValueError("clip_max must be positive")
    _, _, rewards, log_probs, cand_probs, _ = _extract_contextual_arrays(
        trajectories, candidate_policy
    )
    raw_weights = cand_probs / log_probs
    clipped = np.minimum(raw_weights, clip_max)
    scores = clipped * rewards
    diag = compute_weight_diagnostics(raw_weights, logging_probs=log_probs, candidate_probs=cand_probs)
    val, se, lo, hi = _compute_ci(scores, alpha=alpha, ci_method=ci_method, n_bootstrap=n_bootstrap, seed=seed)
    return EstimateResult(
        estimator="cips",
        value=val,
        std_error=se,
        ci_low=lo,
        ci_high=hi,
        alpha=alpha,
        n_samples=len(trajectories),
        diagnostics=diag,
        per_sample_estimates=scores,
        metadata={
            "clip_max": float(clip_max),
            "clip_fraction": float(np.mean(raw_weights > clip_max)),
            "max_unclipped_weight": float(np.max(raw_weights)),
        },
    )


def doubly_robust(
    trajectories: Sequence[Trajectory],
    candidate_policy: Policy | None = None,
    reward_model: CrossFittedRewardModel | None = None,
    model_kind: ModelKind = "ridge",
    n_splits: int = 5,
    clip_max: float | None = None,
    alpha: float = 0.05,
    ci_method: CIMethod = "asymptotic",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> EstimateResult:
    """Cross-fitted Doubly Robust (DR) estimator (Dudik et al., 2011; Chernozhukov et al., 2018)."""
    X, actions, rewards, log_probs, cand_probs, full_probs = _extract_contextual_arrays(
        trajectories, candidate_policy
    )
    if full_probs is None:
        raise ValueError("Doubly Robust requires candidate_policy or candidate_action_probs on steps")
    num_actions = full_probs.shape[1]
    rm = reward_model or CrossFittedRewardModel(
        num_actions=num_actions, kind=model_kind, n_splits=n_splits, seed=seed
    )
    q_oof = rm.fit_predict_oof(X, actions, rewards)
    v_hat = np.sum(full_probs * q_oof, axis=1)
    q_taken = q_oof[np.arange(len(trajectories)), actions]

    raw_weights = cand_probs / log_probs
    weights = np.minimum(raw_weights, clip_max) if clip_max is not None else raw_weights
    scores = v_hat + weights * (rewards - q_taken)

    diag = compute_weight_diagnostics(raw_weights, logging_probs=log_probs, candidate_probs=cand_probs)
    val, se, lo, hi = _compute_ci(scores, alpha=alpha, ci_method=ci_method, n_bootstrap=n_bootstrap, seed=seed)
    return EstimateResult(
        estimator="dr" if clip_max is None else "cdr",
        value=val,
        std_error=se,
        ci_low=lo,
        ci_high=hi,
        alpha=alpha,
        n_samples=len(trajectories),
        diagnostics=diag,
        per_sample_estimates=scores,
        metadata={
            "model_kind": rm.kind,
            "n_splits": rm.n_splits,
            "clip_max": clip_max,
            "clip_fraction": 0.0 if clip_max is None else float(np.mean(raw_weights > clip_max)),
        },
    )


def _trajectory_step_ratios(
    trajectories: Sequence[Trajectory],
    candidate_policy: Policy | None,
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    """Compute per-step ratios rho_{0:t} and step rewards for multi-step trajectories."""
    if not trajectories:
        raise ValueError("trajectories must be non-empty")

    cum_ratios_list: list[np.ndarray] = []
    step_rewards_list: list[np.ndarray] = []
    final_weights: list[float] = []
    min_log_probs: list[float] = []

    for traj in trajectories:
        h = traj.horizon
        cum_ratios = np.zeros(h, dtype=np.float64)
        rewards = np.zeros(h, dtype=np.float64)
        running = 1.0
        min_lp = 1.0
        for t, step in enumerate(traj.steps):
            if candidate_policy is not None:
                c_prob = candidate_policy.prob(step.context_array(), step.action)
            else:
                if step.candidate_prob is None:
                    raise ValueError("candidate_policy is None and candidate_prob is missing")
                c_prob = float(step.candidate_prob)
            running *= c_prob / step.logging_prob
            cum_ratios[t] = running
            rewards[t] = step.reward
            min_lp = min(min_lp, step.logging_prob)
        cum_ratios_list.append(cum_ratios)
        step_rewards_list.append(rewards)
        final_weights.append(running)
        min_log_probs.append(min_lp)

    return (
        cum_ratios_list,
        step_rewards_list,
        np.asarray(final_weights, dtype=np.float64),
        np.asarray(min_log_probs, dtype=np.float64),
    )


def trajectory_ips(
    trajectories: Sequence[Trajectory],
    candidate_policy: Policy | None = None,
    alpha: float = 0.05,
    ci_method: CIMethod = "asymptotic",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> EstimateResult:
    """Full-trajectory Importance Sampling (IS) estimator for sequential MDPs."""
    _, _, final_weights, min_log_probs = _trajectory_step_ratios(trajectories, candidate_policy)
    returns = np.asarray([t.total_reward for t in trajectories], dtype=np.float64)
    scores = final_weights * returns
    diag = compute_weight_diagnostics(final_weights, logging_probs=min_log_probs)
    val, se, lo, hi = _compute_ci(scores, alpha=alpha, ci_method=ci_method, n_bootstrap=n_bootstrap, seed=seed)
    return EstimateResult(
        estimator="trajectory_ips",
        value=val,
        std_error=se,
        ci_low=lo,
        ci_high=hi,
        alpha=alpha,
        n_samples=len(trajectories),
        diagnostics=diag,
        per_sample_estimates=scores,
    )


def pdis(
    trajectories: Sequence[Trajectory],
    candidate_policy: Policy | None = None,
    alpha: float = 0.05,
    ci_method: CIMethod = "asymptotic",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> EstimateResult:
    """Per-Decision Importance Sampling (PDIS) estimator (Precup et al., 2000)."""
    cum_ratios_list, step_rewards_list, final_weights, min_log_probs = _trajectory_step_ratios(
        trajectories, candidate_policy
    )
    scores = np.zeros(len(trajectories), dtype=np.float64)
    for i, traj in enumerate(trajectories):
        gammas = traj.discount ** np.arange(traj.horizon, dtype=np.float64)
        scores[i] = float(np.sum(gammas * cum_ratios_list[i] * step_rewards_list[i]))

    diag = compute_weight_diagnostics(final_weights, logging_probs=min_log_probs)
    val, se, lo, hi = _compute_ci(scores, alpha=alpha, ci_method=ci_method, n_bootstrap=n_bootstrap, seed=seed)
    return EstimateResult(
        estimator="pdis",
        value=val,
        std_error=se,
        ci_low=lo,
        ci_high=hi,
        alpha=alpha,
        n_samples=len(trajectories),
        diagnostics=diag,
        per_sample_estimates=scores,
    )


def wpdis(
    trajectories: Sequence[Trajectory],
    candidate_policy: Policy | None = None,
    alpha: float = 0.05,
    ci_method: CIMethod = "asymptotic",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> EstimateResult:
    """Weighted Per-Decision Importance Sampling (WPDIS) estimator."""
    cum_ratios_list, step_rewards_list, final_weights, min_log_probs = _trajectory_step_ratios(
        trajectories, candidate_policy
    )
    n = len(trajectories)
    max_h = max(t.horizon for t in trajectories)
    gamma = trajectories[0].discount

    step_est = np.zeros(max_h, dtype=np.float64)
    step_w_sum = np.zeros(max_h, dtype=np.float64)
    for t in range(max_h):
        w_t = np.array([cum_ratios_list[i][t] if t < trajectories[i].horizon else 0.0 for i in range(n)])
        r_t = np.array([step_rewards_list[i][t] if t < trajectories[i].horizon else 0.0 for i in range(n)])
        s_w = float(np.sum(w_t))
        step_w_sum[t] = s_w
        if s_w > 0.0:
            step_est[t] = float(np.sum(w_t * r_t) / s_w)

    gammas = gamma ** np.arange(max_h, dtype=np.float64)
    est = float(np.sum(gammas * step_est))

    # First-order influence function for trajectory-level variance and paired tests
    influence = np.full(n, est, dtype=np.float64)
    for t in range(max_h):
        if step_w_sum[t] <= 0.0:
            continue
        w_t = np.array([cum_ratios_list[i][t] if t < trajectories[i].horizon else 0.0 for i in range(n)])
        r_t = np.array([step_rewards_list[i][t] if t < trajectories[i].horizon else 0.0 for i in range(n)])
        influence += (gammas[t] * n / step_w_sum[t]) * w_t * (r_t - step_est[t])

    diag = compute_weight_diagnostics(final_weights, logging_probs=min_log_probs)
    val, se, lo, hi = _compute_ci(influence, alpha=alpha, ci_method=ci_method, n_bootstrap=n_bootstrap, seed=seed)
    val = est
    return EstimateResult(
        estimator="wpdis",
        value=val,
        std_error=se,
        ci_low=lo,
        ci_high=hi,
        alpha=alpha,
        n_samples=n,
        diagnostics=diag,
        per_sample_estimates=influence,
    )


def step_doubly_robust(
    trajectories: Sequence[Trajectory],
    candidate_policy: Policy,
    q_model: CrossFittedStepQModel | None = None,
    model_kind: ModelKind = "ridge",
    n_splits: int = 5,
    clip_max: float | None = None,
    alpha: float = 0.05,
    ci_method: CIMethod = "asymptotic",
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> EstimateResult:
    """Step-wise Doubly Robust (Step-DR) estimator (Jiang & Li, 2016; Thomas & Brunskill, 2016).

    Uses trajectory-level K-fold cross-fitted backward FQE for Q_t(s_t, a_t):
        V_StepDR^(i) = sum_{t=0}^{H-1} gamma^t [ rho_{0:t-1} V_hat_t(s_t) + rho_{0:t} (r_t - Q_hat_t(s_t, a_t)) ]
    """
    cum_ratios_list, step_rewards_list, final_weights, min_log_probs = _trajectory_step_ratios(
        trajectories, candidate_policy
    )
    qm = q_model or CrossFittedStepQModel(
        num_actions=candidate_policy.num_actions, kind=model_kind, n_splits=n_splits, seed=seed
    )
    oof_q = qm.fit_predict_oof(trajectories, candidate_policy)

    n = len(trajectories)
    scores = np.zeros(n, dtype=np.float64)
    for i, traj in enumerate(trajectories):
        g = 1.0
        total = 0.0
        cum_ratios = cum_ratios_list[i]
        for t, step in enumerate(traj.steps):
            probs = (
                np.asarray(step.candidate_action_probs, dtype=np.float64)
                if step.candidate_action_probs is not None
                else candidate_policy.action_probs(step.context_array())
            )
            q_t = oof_q[i][t]
            v_t = float(np.dot(probs, q_t))
            q_taken = float(q_t[step.action])
            rho_prev = 1.0 if t == 0 else float(cum_ratios[t - 1])
            rho_curr = float(cum_ratios[t])
            if clip_max is not None:
                rho_prev = min(rho_prev, clip_max)
                rho_curr = min(rho_curr, clip_max)
            total += g * (rho_prev * v_t + rho_curr * (step.reward - q_taken))
            g *= traj.discount
        scores[i] = total

    diag = compute_weight_diagnostics(final_weights, logging_probs=min_log_probs)
    val, se, lo, hi = _compute_ci(scores, alpha=alpha, ci_method=ci_method, n_bootstrap=n_bootstrap, seed=seed)
    return EstimateResult(
        estimator="step_dr",
        value=val,
        std_error=se,
        ci_low=lo,
        ci_high=hi,
        alpha=alpha,
        n_samples=n,
        diagnostics=diag,
        per_sample_estimates=scores,
        metadata={"model_kind": qm.kind, "n_splits": qm.n_splits, "clip_max": clip_max},
    )
