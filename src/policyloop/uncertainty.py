"""Confidence intervals, bootstrap inference, and importance-weight diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import stats


@dataclass
class WeightDiagnostics:
    """Diagnostic summary of importance sampling weights for OPE validity checks."""

    n_samples: int
    ess: float
    ess_ratio: float
    max_weight: float
    p99_weight: float
    mean_weight: float
    zero_support_rate: float
    overlap_violation_rate: float
    pareto_k: float | None
    heavy_tail_warning: bool

    def to_dict(self) -> dict[str, float | int | bool | None]:
        return {
            "n_samples": self.n_samples,
            "ess": self.ess,
            "ess_ratio": self.ess_ratio,
            "max_weight": self.max_weight,
            "p99_weight": self.p99_weight,
            "mean_weight": self.mean_weight,
            "zero_support_rate": self.zero_support_rate,
            "overlap_violation_rate": self.overlap_violation_rate,
            "pareto_k": self.pareto_k,
            "heavy_tail_warning": self.heavy_tail_warning,
        }


def estimate_pareto_k(weights: np.ndarray, tail_fraction: float = 0.2) -> float | None:
    """Estimate the Generalized Pareto tail shape parameter k-hat for importance weights.

    Follows the PSIS diagnostic convention (Vehtari et al., 2024):
    - k-hat < 0.5: reliable finite-variance importance sampling
    - 0.5 <= k-hat <= 0.7: moderate tail, interpret with caution
    - k-hat > 0.7: heavy-tailed weights, asymptotic intervals may under-cover
    """
    w = np.asarray(weights, dtype=np.float64)
    w = w[np.isfinite(w) & (w > 0.0)]
    if w.size < 25:
        return None
    w_sorted = np.sort(w)
    m = max(10, min(int(np.ceil(w_sorted.size * tail_fraction)), w_sorted.size // 2))
    threshold = w_sorted[-m - 1]
    excesses = w_sorted[-m:] - threshold
    excesses = excesses[excesses > 0.0]
    if excesses.size < 8:
        return 0.0
    try:
        shape, _, _ = stats.genpareto.fit(excesses, floc=0.0)
        if not np.isfinite(shape):
            return None
        return float(np.clip(shape, -1.0, 5.0))
    except Exception:
        return None


def compute_weight_diagnostics(
    weights: np.ndarray,
    logging_probs: np.ndarray | None = None,
    candidate_probs: np.ndarray | None = None,
    min_propensity: float = 0.01,
    pareto_k_threshold: float = 0.7,
) -> WeightDiagnostics:
    """Compute Kish's ESS, overlap violations, tail quantiles, and Pareto k-hat."""
    w = np.asarray(weights, dtype=np.float64)
    n = int(w.size)
    if n == 0:
        return WeightDiagnostics(
            n_samples=0,
            ess=0.0,
            ess_ratio=0.0,
            max_weight=0.0,
            p99_weight=0.0,
            mean_weight=0.0,
            zero_support_rate=0.0,
            overlap_violation_rate=0.0,
            pareto_k=None,
            heavy_tail_warning=True,
        )

    sum_w = float(np.sum(w))
    sum_w2 = float(np.sum(w * w))
    ess = (sum_w * sum_w / sum_w2) if sum_w2 > 0.0 else 0.0
    ess_ratio = ess / n

    if logging_probs is not None:
        lp = np.asarray(logging_probs, dtype=np.float64)
        if candidate_probs is not None:
            cp = np.asarray(candidate_probs, dtype=np.float64)
            # Overlap violation: candidate puts non-trivial mass where logging propensity is tiny
            overlap_viol = float(np.mean((cp > min_propensity) & (lp < min_propensity)))
            zero_support = float(np.mean((cp > 1e-6) & (lp <= 1e-9)))
        else:
            overlap_viol = float(np.mean(lp < min_propensity))
            zero_support = float(np.mean(lp <= 1e-9))
    else:
        overlap_viol = float(np.mean(w > 1.0 / max(min_propensity, 1e-6)))
        zero_support = 0.0

    pareto_k = estimate_pareto_k(w)
    heavy_tail = bool(
        (pareto_k is not None and pareto_k > pareto_k_threshold)
        or ess_ratio < 0.05
        or float(np.max(w)) > 50.0
    )

    return WeightDiagnostics(
        n_samples=n,
        ess=float(ess),
        ess_ratio=float(ess_ratio),
        max_weight=float(np.max(w)),
        p99_weight=float(np.percentile(w, 99)),
        mean_weight=float(np.mean(w)),
        zero_support_rate=zero_support,
        overlap_violation_rate=overlap_viol,
        pareto_k=pareto_k,
        heavy_tail_warning=heavy_tail,
    )


def asymptotic_ci(values: np.ndarray, alpha: float = 0.05) -> tuple[float, float, float, float]:
    """Return (mean, std_error, ci_low, ci_high) using a normal approximation."""
    x = np.asarray(values, dtype=np.float64)
    n = x.size
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    mean = float(np.mean(x))
    if n == 1:
        return mean, 0.0, mean, mean
    se = float(np.std(x, ddof=1) / np.sqrt(n))
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return mean, se, mean - z * se, mean + z * se


def snips_asymptotic_ci(
    weights: np.ndarray,
    rewards: np.ndarray,
    alpha: float = 0.05,
) -> tuple[float, float, float, float]:
    """Return (estimate, std_error, ci_low, ci_high) for SNIPS via the delta method."""
    w = np.asarray(weights, dtype=np.float64)
    r = np.asarray(rewards, dtype=np.float64)
    sum_w = float(np.sum(w))
    if w.size == 0 or sum_w <= 0.0:
        return 0.0, 0.0, 0.0, 0.0
    est = float(np.sum(w * r) / sum_w)
    # Delta-method variance: Var(sum w_i r_i / sum w_i) approx sum w_i^2 (r_i - est)^2 / (sum w_i)^2
    se = float(np.sqrt(np.sum((w * (r - est)) ** 2)) / sum_w)
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    return est, se, est - z * se, est + z * se


def bootstrap_ci(
    values: np.ndarray,
    alpha: float = 0.05,
    n_bootstrap: int = 1000,
    method: Literal["percentile", "bca"] = "percentile",
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Nonparametric bootstrap CI for the sample mean (percentile or BCa)."""
    x = np.asarray(values, dtype=np.float64)
    n = x.size
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    theta_hat = float(np.mean(x))
    if n == 1 or float(np.std(x)) == 0.0:
        return theta_hat, 0.0, theta_hat, theta_hat

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot_means = np.mean(x[idx], axis=1)
    se = float(np.std(boot_means, ddof=1))

    if method == "percentile":
        lo = float(np.quantile(boot_means, alpha / 2.0))
        hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
        return theta_hat, se, lo, hi

    if method != "bca":
        raise ValueError(f"Unknown bootstrap method: {method}")

    # Bias-corrected and accelerated (BCa) bootstrap (Efron, 1987)
    prop_less = float(np.mean(boot_means < theta_hat))
    prop_less = float(np.clip(prop_less, 1.0 / (n_bootstrap + 1), 1.0 - 1.0 / (n_bootstrap + 1)))
    z0 = float(stats.norm.ppf(prop_less))

    # Jackknife acceleration
    total = float(np.sum(x))
    jack = (total - x) / (n - 1)
    jack_mean = float(np.mean(jack))
    diff = jack_mean - jack
    denom = float(6.0 * (np.sum(diff ** 2) ** 1.5))
    accel = float(np.sum(diff ** 3) / denom) if denom > 0.0 else 0.0

    z_lo = float(stats.norm.ppf(alpha / 2.0))
    z_hi = float(stats.norm.ppf(1.0 - alpha / 2.0))

    def _adj_quantile(z_alpha: float) -> float:
        num = z0 + z_alpha
        den = 1.0 - accel * num
        if abs(den) < 1e-12:
            return alpha / 2.0 if z_alpha < 0 else 1.0 - alpha / 2.0
        q = float(stats.norm.cdf(z0 + num / den))
        return float(np.clip(q, 1.0 / (n_bootstrap + 1), 1.0 - 1.0 / (n_bootstrap + 1)))

    q_lo = _adj_quantile(z_lo)
    q_hi = _adj_quantile(z_hi)
    lo = float(np.quantile(boot_means, min(q_lo, q_hi)))
    hi = float(np.quantile(boot_means, max(q_lo, q_hi)))
    return theta_hat, se, lo, hi


def paired_improvement_ci(
    candidate_scores: np.ndarray,
    baseline_scores: np.ndarray,
    alpha: float = 0.05,
    n_bootstrap: int = 1000,
    method: Literal["asymptotic", "percentile", "bca"] = "bca",
    seed: int = 42,
) -> tuple[float, float, float, float]:
    """Paired confidence interval for policy improvement Delta = V(pi_e) - V(pi_0)."""
    cand = np.asarray(candidate_scores, dtype=np.float64)
    base = np.asarray(baseline_scores, dtype=np.float64)
    if cand.shape != base.shape:
        raise ValueError(f"Score arrays must match in shape: {cand.shape} vs {base.shape}")
    diffs = cand - base
    if method == "asymptotic":
        return asymptotic_ci(diffs, alpha=alpha)
    return bootstrap_ci(diffs, alpha=alpha, n_bootstrap=n_bootstrap, method=method, seed=seed)
