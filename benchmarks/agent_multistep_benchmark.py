"""Benchmark 2: Multi-Step Tool-Use Agent Trajectory OPE (Trajectory IPS, PDIS, WPDIS, Step-DR)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from policyloop.estimators import pdis, step_doubly_robust, trajectory_ips, wpdis
from policyloop.schema import DecisionStep, LinearSoftmaxPolicy, Trajectory

STATE_DIM = 5  # [evidence_coverage, verification_score, cache_staleness, budget_left, step_progress]
NUM_ACTIONS = 4  # 0: fast_search, 1: deep_search, 2: verify_citations, 3: synthesize_direct
DISCOUNT = 0.95


def make_agent_policies() -> tuple[LinearSoftmaxPolicy, LinearSoftmaxPolicy, LinearSoftmaxPolicy]:
    """Return (logging_policy, cand_moderate_shift, cand_high_shift)."""
    w_log = np.array(
        [
            [-0.6, -0.2, 0.3, 0.4, -0.5],  # fast_search
            [-0.8, 0.1, 0.4, 0.5, -0.3],  # deep_search
            [0.5, -0.8, 0.6, 0.1, 0.2],   # verify_citations
            [0.9, 0.7, -0.4, -0.5, 0.8],  # synthesize_direct
        ],
        dtype=np.float64,
    )
    b_log = np.array([0.25, 0.10, -0.05, 0.05], dtype=np.float64)

    w_mod = w_log * 1.6
    b_mod = np.array([-0.10, 0.35, 0.30, 0.15], dtype=np.float64)

    w_high = w_log * 2.4
    b_high = np.array([-0.35, 0.55, 0.45, 0.20], dtype=np.float64)

    log_pol = LinearSoftmaxPolicy(w_log, b_log, temperature=1.1, epsilon=0.25, name="agent_log")
    cand_mod = LinearSoftmaxPolicy(w_mod, b_mod, temperature=0.85, epsilon=0.12, name="agent_cand_moderate")
    cand_high = LinearSoftmaxPolicy(w_high, b_high, temperature=0.65, epsilon=0.06, name="agent_cand_high")
    return log_pol, cand_mod, cand_high


def rollout_agent_trajectories(
    policy: LinearSoftmaxPolicy,
    horizon: int,
    n_episodes: int,
    rng: np.random.Generator,
    candidate_policy: LinearSoftmaxPolicy | None = None,
) -> list[Trajectory]:
    """Simulate multi-step tool-use agent trajectories with stochastic transitions and failure modes."""
    trajs: list[Trajectory] = []
    for i in range(n_episodes):
        # Initial state
        evidence = float(rng.uniform(0.10, 0.35))
        verified = float(rng.uniform(0.05, 0.25))
        staleness = float(rng.uniform(0.10, 0.80))
        budget = 1.0

        steps: list[DecisionStep] = []
        episode_tags: set[str] = set()

        for t in range(horizon):
            progress = t / max(horizon - 1, 1)
            state = np.array([evidence, verified, staleness, budget, progress], dtype=np.float64)
            action, p0 = policy.sample_action(state, rng)

            # Stochastic step transitions & rewards
            timeout = False
            citation_err = False
            if action == 0:  # fast_search
                gain = float(rng.normal(0.22 - 0.10 * staleness, 0.06))
                evidence = float(np.clip(evidence + gain, 0.0, 1.0))
                budget = max(0.0, budget - 0.18)
                r = 0.18 * gain - 0.04 * staleness
            elif action == 1:  # deep_search
                timeout = bool(rng.random() < 0.08)
                gain = 0.02 if timeout else float(rng.normal(0.36, 0.07))
                evidence = float(np.clip(evidence + gain, 0.0, 1.0))
                staleness = max(0.0, staleness - 0.35)
                budget = max(0.0, budget - 0.28)
                r = (-0.12 if timeout else 0.26 * gain) - 0.03
                if timeout:
                    episode_tags.add("tool_timeout_loop")
            elif action == 2:  # verify_citations
                v_gain = float(rng.normal(0.38 * evidence + 0.10, 0.06))
                verified = float(np.clip(verified + v_gain, 0.0, 1.0))
                staleness = max(0.0, staleness - 0.15)
                budget = max(0.0, budget - 0.20)
                r = 0.24 * v_gain
            else:  # synthesize_direct
                citation_err = bool(verified < 0.35 and rng.random() < 0.45)
                quality = 0.55 * evidence + 0.45 * verified - (0.28 if citation_err else 0.0)
                budget = max(0.0, budget - 0.15)
                r = quality * (0.45 + 0.55 * progress)
                if citation_err:
                    episode_tags.add("citation_drift")

            # Terminal synthesis bonus on final step
            if t == horizon - 1:
                r += 0.50 * evidence + 0.45 * verified - 0.15 * staleness
            r = float(r + rng.normal(0.0, 0.08))

            cand_prob = None
            cand_probs_list = None
            if candidate_policy is not None:
                c_probs = candidate_policy.action_probs(state)
                cand_prob = float(c_probs[action])
                cand_probs_list = c_probs.tolist()

            steps.append(
                DecisionStep(
                    step_index=t,
                    context=state.tolist(),
                    action=action,
                    logging_prob=p0,
                    reward=r,
                    candidate_prob=cand_prob,
                    candidate_action_probs=cand_probs_list,
                    metadata={"tool_timeout": timeout, "citation_error": citation_err},
                )
            )

        traj = Trajectory(
            trajectory_id=f"ag-{horizon}-{i}",
            steps=steps,
            discount=DISCOUNT,
            outcome="failure" if episode_tags else "success",
            failure_tags=sorted(episode_tags),
        )
        trajs.append(traj)
    return trajs


def run_agent_multistep_benchmark(
    out_dir: Path,
    horizons: list[int] | None = None,
    n_trajectories: int = 1000,
    n_trials: int = 25,
    base_seed: int = 5000,
) -> dict[str, Any]:
    """Run Benchmark 2 across horizon lengths and policy divergence regimes."""
    out_dir.mkdir(parents=True, exist_ok=True)
    hs = horizons or [3, 4, 5]
    log_pol, cand_mod, cand_high = make_agent_policies()

    regimes = [("moderate_shift", cand_mod), ("high_shift", cand_high)]
    est_names = ["trajectory_ips", "pdis", "wpdis", "step_dr"]
    rows: list[dict[str, Any]] = []

    for regime_name, cand_pol in regimes:
        for h in hs:
            # Ground truth via 30,000 Monte Carlo rollouts
            mc_trajs = rollout_agent_trajectories(cand_pol, horizon=h, n_episodes=30_000, rng=np.random.default_rng(9000 + h + (0 if regime_name == "moderate_shift" else 100)))
            true_v = float(np.mean([t.total_reward for t in mc_trajs]))

            metrics: dict[str, dict[str, list[float]]] = {
                e: {"val": [], "cover": [], "width": [], "ess": []} for e in est_names
            }
            for trial in range(n_trials):
                seed = base_seed + (0 if regime_name == "moderate_shift" else 10000) + h * 100 + trial
                trajs = rollout_agent_trajectories(
                    log_pol,
                    horizon=h,
                    n_episodes=n_trajectories,
                    rng=np.random.default_rng(seed),
                    candidate_policy=cand_pol,
                )
                results = {
                    "trajectory_ips": trajectory_ips(trajs, None, seed=seed),
                    "pdis": pdis(trajs, None, seed=seed),
                    "wpdis": wpdis(trajs, None, seed=seed),
                    "step_dr": step_doubly_robust(trajs, cand_pol, model_kind="ridge", n_splits=5, seed=seed),
                }
                for e, res in results.items():
                    metrics[e]["val"].append(res.value)
                    metrics[e]["cover"].append(1.0 if (res.ci_low <= true_v <= res.ci_high) else 0.0)
                    metrics[e]["width"].append(res.ci_high - res.ci_low)
                    metrics[e]["ess"].append(res.ess)

            for e in est_names:
                vals = np.asarray(metrics[e]["val"], dtype=np.float64)
                rows.append(
                    {
                        "regime": regime_name,
                        "horizon": h,
                        "n_trajectories": n_trajectories,
                        "estimator": e,
                        "true_v_candidate": true_v,
                        "bias": float(np.mean(vals - true_v)),
                        "rmse": float(np.sqrt(np.mean((vals - true_v) ** 2))),
                        "ci_coverage_95": float(np.mean(metrics[e]["cover"])),
                        "mean_ci_width": float(np.mean(metrics[e]["width"])),
                        "mean_ess": float(np.mean(metrics[e]["ess"])),
                        "n_trials": n_trials,
                    }
                )

    payload = {
        "benchmark": "agent_multistep",
        "horizons": hs,
        "n_trajectories": n_trajectories,
        "n_trials": n_trials,
        "rows": rows,
    }
    (out_dir / "agent_multistep_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "agent_multistep_results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    return payload


if __name__ == "__main__":
    run_agent_multistep_benchmark(Path("benchmarks/results"))
