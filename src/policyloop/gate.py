"""Statistical Release Gate combining OPE, ESS support checks, and failure-slice non-regression."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np

from policyloop.estimators import (
    EstimateResult,
    clipped_ips,
    direct_method,
    doubly_robust,
    ips,
    pdis,
    snips,
    step_doubly_robust,
    trajectory_ips,
    wpdis,
)
from policyloop.failure_miner import EvalSuite
from policyloop.reward_model import ModelKind
from policyloop.schema import Policy, Trajectory
from policyloop.uncertainty import WeightDiagnostics, paired_improvement_ci

DecisionLabel = Literal[
    "PROMOTE",
    "HOLD_LOW_SUPPORT",
    "REJECT_REGRESSION",
    "REJECT_NO_GAIN",
]


@dataclass
class GateConfig:
    """Configuration thresholds for ReleaseGate statistical promotion decisions."""

    estimator: str = "dr"
    model_kind: ModelKind = "ridge"
    alpha: float = 0.05
    ci_method: Literal["asymptotic", "percentile", "bca"] = "bca"
    n_bootstrap: int = 500
    min_improvement_lcb: float = 0.0
    min_ess: float = 50.0
    min_ess_ratio: float = 0.05
    max_overlap_violation: float = 0.05
    max_pareto_k: float | None = 0.8
    clip_max: float | None = None
    check_support: bool = True
    check_failure_slices: bool = True
    min_slice_samples: int = 15
    min_slice_ess: float = 8.0
    slice_regression_tolerance: float = 0.02
    seed: int = 42


@dataclass
class SliceGateResult:
    """Per-slice off-policy evaluation outcome on a mined failure slice."""

    slice_name: str
    n_samples: int
    ess: float
    delta: float
    ci_low: float
    ci_high: float
    regressed: bool
    skipped: bool = False
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "slice_name": self.slice_name,
            "n_samples": self.n_samples,
            "ess": self.ess,
            "delta": self.delta,
            "ci_low": self.ci_low,
            "ci_high": self.ci_high,
            "regressed": self.regressed,
            "skipped": self.skipped,
            "reason": self.reason,
        }


@dataclass
class GateDecision:
    """Structured statistical release decision with full audit rationale."""

    decision: DecisionLabel
    estimator: str
    baseline_value: float
    candidate_value: float
    overall_delta: float
    overall_ci_low: float
    overall_ci_high: float
    diagnostics: WeightDiagnostics
    slice_results: dict[str, SliceGateResult] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)
    suite_version: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "estimator": self.estimator,
            "baseline_value": self.baseline_value,
            "candidate_value": self.candidate_value,
            "overall_delta": self.overall_delta,
            "overall_ci_low": self.overall_ci_low,
            "overall_ci_high": self.overall_ci_high,
            "diagnostics": self.diagnostics.to_dict(),
            "slice_results": {k: v.to_dict() for k, v in self.slice_results.items()},
            "reasons": list(self.reasons),
            "suite_version": self.suite_version,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True)


def _run_estimator(
    name: str,
    trajectories: Sequence[Trajectory],
    candidate_policy: Policy | None,
    config: GateConfig,
) -> EstimateResult:
    if name == "dm":
        return direct_method(
            trajectories,
            candidate_policy,
            model_kind=config.model_kind,
            alpha=config.alpha,
            seed=config.seed,
        )
    if name == "ips":
        return ips(trajectories, candidate_policy, alpha=config.alpha, seed=config.seed)
    if name == "snips":
        return snips(trajectories, candidate_policy, alpha=config.alpha, seed=config.seed)
    if name == "cips":
        return clipped_ips(
            trajectories,
            candidate_policy,
            clip_max=config.clip_max or 10.0,
            alpha=config.alpha,
            seed=config.seed,
        )
    if name == "dr":
        return doubly_robust(
            trajectories,
            candidate_policy,
            model_kind=config.model_kind,
            clip_max=config.clip_max,
            alpha=config.alpha,
            seed=config.seed,
        )
    if name == "trajectory_ips":
        return trajectory_ips(trajectories, candidate_policy, alpha=config.alpha, seed=config.seed)
    if name == "pdis":
        return pdis(trajectories, candidate_policy, alpha=config.alpha, seed=config.seed)
    if name == "wpdis":
        return wpdis(trajectories, candidate_policy, alpha=config.alpha, seed=config.seed)
    if name == "step_dr":
        if candidate_policy is None:
            raise ValueError("step_dr requires candidate_policy")
        return step_doubly_robust(
            trajectories,
            candidate_policy,
            model_kind=config.model_kind,
            clip_max=config.clip_max,
            alpha=config.alpha,
            seed=config.seed,
        )
    raise ValueError(f"Unknown estimator: {name}")


class ReleaseGate:
    """Evaluates whether a candidate policy should be promoted over the deployed baseline."""

    def __init__(self, config: GateConfig | None = None) -> None:
        self.config = config or GateConfig()

    def evaluate(
        self,
        logged_trajectories: Sequence[Trajectory],
        candidate_policy: Policy | None = None,
        failure_suite: EvalSuite | None = None,
        baseline_policy: Policy | None = None,
    ) -> GateDecision:
        """Run OPE, support validity checks, and failure-slice regression checks."""
        cfg = self.config
        cand_est = _run_estimator(cfg.estimator, logged_trajectories, candidate_policy, cfg)

        # Baseline scores: if baseline_policy is supplied, evaluate it off-policy too;
        # otherwise the logged trajectories were collected under pi_0, so observed returns are unbiased for V(pi_0).
        if baseline_policy is not None:
            base_est = _run_estimator(cfg.estimator, logged_trajectories, baseline_policy, cfg)
            base_scores = base_est.per_sample_estimates
            base_val = base_est.value
        else:
            base_scores = np.asarray([t.total_reward for t in logged_trajectories], dtype=np.float64)
            base_val = float(np.mean(base_scores))

        delta, _, ci_lo, ci_hi = paired_improvement_ci(
            cand_est.per_sample_estimates,
            base_scores,
            alpha=cfg.alpha,
            n_bootstrap=cfg.n_bootstrap,
            method=cfg.ci_method,
            seed=cfg.seed,
        )

        reasons: list[str] = []
        diag = cand_est.diagnostics

        # 1. Support / overlap validity checks
        if cfg.check_support:
            support_failures: list[str] = []
            if diag.ess < cfg.min_ess:
                support_failures.append(f"ESS {diag.ess:.1f} < min_ess {cfg.min_ess:.1f}")
            if diag.ess_ratio < cfg.min_ess_ratio:
                support_failures.append(
                    f"ESS ratio {diag.ess_ratio:.3f} < min_ess_ratio {cfg.min_ess_ratio:.3f}"
                )
            if diag.overlap_violation_rate > cfg.max_overlap_violation:
                support_failures.append(
                    f"overlap violation {diag.overlap_violation_rate:.3f} > {cfg.max_overlap_violation:.3f}"
                )
            if (
                cfg.max_pareto_k is not None
                and diag.pareto_k is not None
                and diag.pareto_k > cfg.max_pareto_k
            ):
                support_failures.append(
                    f"Pareto k-hat {diag.pareto_k:.2f} > max_pareto_k {cfg.max_pareto_k:.2f}"
                )
            if support_failures:
                return GateDecision(
                    decision="HOLD_LOW_SUPPORT",
                    estimator=cfg.estimator,
                    baseline_value=base_val,
                    candidate_value=cand_est.value,
                    overall_delta=delta,
                    overall_ci_low=ci_lo,
                    overall_ci_high=ci_hi,
                    diagnostics=diag,
                    reasons=support_failures,
                    suite_version=None if failure_suite is None else failure_suite.version,
                )

        # 2. Failure-slice non-regression checks
        slice_results: dict[str, SliceGateResult] = {}
        regressed_slices: list[str] = []
        if cfg.check_failure_slices and failure_suite is not None:
            for slice_name, mined_trajs in sorted(failure_suite.slices.items()):
                # Prefer unconditioned context-slice trajectories from logged_trajectories
                # to avoid post-outcome selection bias in importance weights.
                context_slice_trajs = [
                    t
                    for t in logged_trajectories
                    if t.metadata.get("slice") == slice_name
                    or t.metadata.get("query_type") == slice_name
                    or any(
                        s.metadata.get("slice") == slice_name or s.metadata.get("query_type") == slice_name
                        for s in t.steps
                    )
                ]
                slice_trajs = context_slice_trajs if len(context_slice_trajs) >= cfg.min_slice_samples else mined_trajs
                if len(slice_trajs) < cfg.min_slice_samples:
                    slice_results[slice_name] = SliceGateResult(
                        slice_name=slice_name,
                        n_samples=len(slice_trajs),
                        ess=0.0,
                        delta=0.0,
                        ci_low=0.0,
                        ci_high=0.0,
                        regressed=False,
                        skipped=True,
                        reason=f"n={len(slice_trajs)} < min_slice_samples={cfg.min_slice_samples}",
                    )
                    continue

                s_cand = _run_estimator(cfg.estimator, slice_trajs, candidate_policy, cfg)
                if baseline_policy is not None:
                    s_base_scores = _run_estimator(
                        cfg.estimator, slice_trajs, baseline_policy, cfg
                    ).per_sample_estimates
                else:
                    s_base_scores = np.asarray([t.total_reward for t in slice_trajs], dtype=np.float64)

                s_delta, _, s_lo, s_hi = paired_improvement_ci(
                    s_cand.per_sample_estimates,
                    s_base_scores,
                    alpha=cfg.alpha,
                    n_bootstrap=min(cfg.n_bootstrap, 300),
                    method="asymptotic" if len(slice_trajs) < 30 else cfg.ci_method,
                    seed=cfg.seed,
                )
                if s_cand.ess < cfg.min_slice_ess:
                    slice_results[slice_name] = SliceGateResult(
                        slice_name=slice_name,
                        n_samples=len(slice_trajs),
                        ess=s_cand.ess,
                        delta=s_delta,
                        ci_low=s_lo,
                        ci_high=s_hi,
                        regressed=False,
                        skipped=True,
                        reason=f"slice ESS {s_cand.ess:.1f} < min_slice_ess={cfg.min_slice_ess:.1f}",
                    )
                    continue

                # Flag regression if point estimate drops below -tolerance AND upper CI does not clearly exceed +tolerance
                regressed = bool(s_delta < -cfg.slice_regression_tolerance and s_hi < cfg.slice_regression_tolerance)
                reason = (
                    f"slice '{slice_name}' regressed: delta={s_delta:+.4f}, CI=[{s_lo:+.4f}, {s_hi:+.4f}]"
                    if regressed
                    else "non-regressing"
                )
                if regressed:
                    regressed_slices.append(reason)
                slice_results[slice_name] = SliceGateResult(
                    slice_name=slice_name,
                    n_samples=len(slice_trajs),
                    ess=s_cand.ess,
                    delta=s_delta,
                    ci_low=s_lo,
                    ci_high=s_hi,
                    regressed=regressed,
                    skipped=False,
                    reason=reason,
                )

        if regressed_slices:
            return GateDecision(
                decision="REJECT_REGRESSION",
                estimator=cfg.estimator,
                baseline_value=base_val,
                candidate_value=cand_est.value,
                overall_delta=delta,
                overall_ci_low=ci_lo,
                overall_ci_high=ci_hi,
                diagnostics=diag,
                slice_results=slice_results,
                reasons=regressed_slices,
                suite_version=None if failure_suite is None else failure_suite.version,
            )

        # 3. Overall statistical improvement gate
        if ci_lo > cfg.min_improvement_lcb:
            reasons.append(
                f"Overall improvement LCB {ci_lo:+.4f} > threshold {cfg.min_improvement_lcb:+.4f} "
                f"(delta={delta:+.4f}, ESS={diag.ess:.1f})"
            )
            return GateDecision(
                decision="PROMOTE",
                estimator=cfg.estimator,
                baseline_value=base_val,
                candidate_value=cand_est.value,
                overall_delta=delta,
                overall_ci_low=ci_lo,
                overall_ci_high=ci_hi,
                diagnostics=diag,
                slice_results=slice_results,
                reasons=reasons,
                suite_version=None if failure_suite is None else failure_suite.version,
            )

        reasons.append(
            f"Overall improvement LCB {ci_lo:+.4f} <= threshold {cfg.min_improvement_lcb:+.4f} "
            f"(delta={delta:+.4f})"
        )
        return GateDecision(
            decision="REJECT_NO_GAIN",
            estimator=cfg.estimator,
            baseline_value=base_val,
            candidate_value=cand_est.value,
            overall_delta=delta,
            overall_ci_low=ci_lo,
            overall_ci_high=ci_hi,
            diagnostics=diag,
            slice_results=slice_results,
            reasons=reasons,
            suite_version=None if failure_suite is None else failure_suite.version,
        )
