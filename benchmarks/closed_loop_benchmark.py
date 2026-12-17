"""Benchmark 3: Closed-Loop Failure Mining & Statistical Release Gating across 8 deployment rounds."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from benchmarks.rag_ope_benchmark import (
    CONTEXT_DIM,
    DOMAINS,
    NUM_ACTIONS,
    _ACTION_COST,
    _DOMAIN_ACTION_QUALITY,
    _batch_policy_probs,
    expected_rag_reward_matrix,
    generate_rag_trajectories,
    sample_rag_contexts,
)
from policyloop.estimators import direct_method
from policyloop.failure_miner import EvalSuite, FailureMiner
from policyloop.gate import GateConfig, ReleaseGate
from policyloop.schema import LinearSoftmaxPolicy


def _eval_true_policy_metrics(
    policy: LinearSoftmaxPolicy,
    eval_X: np.ndarray,
    eval_domains: np.ndarray,
    eval_r_mat: np.ndarray,
) -> tuple[float, dict[str, float]]:
    """Compute exact overall and per-domain true expected rewards on a large fixed evaluation set."""
    probs = _batch_policy_probs(policy, eval_X)
    exp_r = np.sum(probs * eval_r_mat, axis=1)
    overall = float(np.mean(exp_r))
    per_domain = {DOMAINS[d]: float(np.mean(exp_r[eval_domains == d])) for d in range(len(DOMAINS))}
    return overall, per_domain


def _make_initial_policy() -> LinearSoftmaxPolicy:
    w = np.zeros((NUM_ACTIONS, CONTEXT_DIM), dtype=np.float64)
    w[:, :5] = _DOMAIN_ACTION_QUALITY.T * 0.9
    w[0, :5] += 0.45
    b = -2.2 * _ACTION_COST
    return LinearSoftmaxPolicy(w, b, temperature=1.0, epsilon=0.18, name="init_v0")


def _propose_round_candidate(
    current: LinearSoftmaxPolicy,
    round_idx: int,
    rng: np.random.Generator,
) -> tuple[LinearSoftmaxPolicy, str]:
    """Propose a candidate policy for round_idx from realistic deployment archetypes."""
    archetypes = [
        "genuine_gain",      # R1: balanced improvement
        "slice_regression",  # R2: boosts common domains (+overall) but degrades temporal_freshness & out_of_domain
        "noisy_no_gain",     # R3: zero/negative perturbation
        "genuine_gain",      # R4: second balanced improvement
        "slice_regression",  # R5: cost-cutting shortcut regressing rare slices
        "low_support_risky", # R6: aggressive low-overlap shift with hidden failure-slice drop
        "genuine_gain",      # R7: balanced refinement
        "slice_regression",  # R8: late-stage shortcut regressing rare slices
    ]
    kind = archetypes[(round_idx - 1) % len(archetypes)]

    w = current.weights.copy()
    b = current.bias.copy()

    if kind == "genuine_gain":
        target_w = np.zeros_like(w)
        target_w[:, :5] = _DOMAIN_ACTION_QUALITY.T * 3.8
        target_w[7, 5] = 1.5
        target_w[8, 6] = 1.4
        target_w[8, 7] = 1.8
        w = 0.55 * w + 0.45 * target_w + rng.normal(0.0, 0.05, size=w.shape)
        b = 0.6 * b + 0.4 * (-1.0 * _ACTION_COST)
        pol = LinearSoftmaxPolicy(
            w, b, temperature=0.85, epsilon=max(0.10, current.epsilon * 0.94), name=f"gain_r{round_idx}"
        )
        return pol, kind

    if kind == "slice_regression":
        # Strongly improves factual_lookup & multi_hop (58% of queries) -> positive overall delta,
        # while routing temporal_freshness (2) and out_of_domain (4) to cheap BM25 concise (action 0).
        w[:, 0] = _DOMAIN_ACTION_QUALITY[0] * 5.2
        w[:, 1] = _DOMAIN_ACTION_QUALITY[1] * 4.6
        w[0, 2] += 3.8
        w[0, 4] += 4.2
        w[8, 2] -= 2.6
        w[8, 4] -= 3.0
        pol = LinearSoftmaxPolicy(w, b, temperature=0.75, epsilon=0.10, name=f"shortcut_r{round_idx}")
        return pol, kind

    if kind == "low_support_risky":
        w_bad = w * 2.8 + rng.normal(0.0, 0.4, size=w.shape)
        w_bad[0, 3] += 4.8
        w_bad[0, 4] += 4.2
        pol = LinearSoftmaxPolicy(w_bad, b, temperature=0.12, epsilon=0.002, name=f"risky_r{round_idx}")
        return pol, kind

    # noisy_no_gain
    w_noisy = w + rng.normal(0.0, 0.25, size=w.shape)
    b_noisy = b + rng.normal(0.0, 0.08, size=b.shape)
    pol = LinearSoftmaxPolicy(
        w_noisy, b_noisy, temperature=current.temperature, epsilon=current.epsilon, name=f"noisy_r{round_idx}"
    )
    return pol, kind


def run_closed_loop_benchmark(
    out_dir: Path,
    n_rounds: int = 8,
    n_per_round: int = 1000,
    n_seeds: int = 20,
    base_seed: int = 8000,
) -> dict[str, Any]:
    """Run Benchmark 3 comparing Naive, IPS-Only, DR-Only, and PolicyLoop across 8 rounds."""
    out_dir.mkdir(parents=True, exist_ok=True)

    eval_rng = np.random.default_rng(202603)
    eval_X, eval_domains = sample_rag_contexts(40_000, eval_rng)
    eval_r_mat = expected_rag_reward_matrix(eval_X, eval_domains)

    strategies = ["naive_mean", "ips_only", "dr_only", "policyloop"]
    per_round_records: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []

    for strat in strategies:
        round_overall = np.zeros((n_seeds, n_rounds + 1), dtype=np.float64)
        round_worst_slice = np.zeros((n_seeds, n_rounds + 1), dtype=np.float64)
        round_bad_deploy = np.zeros((n_seeds, n_rounds), dtype=np.float64)
        total_bad_candidates = 0
        total_false_promotes = 0
        total_good_candidates = 0
        total_true_promotes = 0
        total_slice_regressions = 0

        for s_idx in range(n_seeds):
            seed = base_seed + s_idx * 100
            rng = np.random.default_rng(seed)
            deployed = _make_initial_policy()
            miner = FailureMiner(reward_threshold=0.58, max_per_slice=400)
            suite: EvalSuite | None = None

            ov0, dom0 = _eval_true_policy_metrics(deployed, eval_X, eval_domains, eval_r_mat)
            round_overall[s_idx, 0] = ov0
            round_worst_slice[s_idx, 0] = min(dom0.values())

            for r in range(1, n_rounds + 1):
                cand, _ = _propose_round_candidate(deployed, r, rng)
                logs = generate_rag_trajectories(deployed, cand, n=n_per_round, rng=rng)
                suite = miner.mine(logs, version=r, parent_suite=suite)

                cur_ov, cur_dom = _eval_true_policy_metrics(deployed, eval_X, eval_domains, eval_r_mat)
                cand_ov, cand_dom = _eval_true_policy_metrics(cand, eval_X, eval_domains, eval_r_mat)
                max_slice_drop = max(cur_dom[d] - cand_dom[d] for d in DOMAINS)
                is_bad = bool((cand_ov < cur_ov - 0.005) or (max_slice_drop > 0.04))

                if is_bad:
                    total_bad_candidates += 1
                else:
                    total_good_candidates += 1

                promote = False
                if strat == "naive_mean":
                    dm_est = direct_method(logs, None, model_kind="ridge", seed=seed + r)
                    logged_mean = float(np.mean([t.total_reward for t in logs]))
                    promote = dm_est.value > logged_mean
                elif strat == "ips_only":
                    gate = ReleaseGate(
                        GateConfig(
                            estimator="ips",
                            ci_method="asymptotic",
                            check_support=False,
                            check_failure_slices=False,
                            seed=seed + r,
                        )
                    )
                    promote = gate.evaluate(logs, None, failure_suite=None).decision == "PROMOTE"
                elif strat == "dr_only":
                    gate = ReleaseGate(
                        GateConfig(
                            estimator="dr",
                            ci_method="asymptotic",
                            check_support=False,
                            check_failure_slices=False,
                            seed=seed + r,
                        )
                    )
                    promote = gate.evaluate(logs, None, failure_suite=None).decision == "PROMOTE"
                else:  # policyloop
                    gate = ReleaseGate(
                        GateConfig(
                            estimator="dr",
                            ci_method="asymptotic",
                            min_ess=120.0,
                            min_ess_ratio=0.12,
                            max_overlap_violation=0.05,
                            max_pareto_k=0.85,
                            check_support=True,
                            check_failure_slices=True,
                            min_slice_samples=25,
                            min_slice_ess=12.0,
                            slice_regression_tolerance=0.015,
                            seed=seed + r,
                        )
                    )
                    promote = gate.evaluate(logs, None, failure_suite=suite).decision == "PROMOTE"

                if promote:
                    deployed = cand
                    if is_bad:
                        total_false_promotes += 1
                        round_bad_deploy[s_idx, r - 1] = 1.0
                        if max_slice_drop > 0.04:
                            total_slice_regressions += 1
                    else:
                        total_true_promotes += 1

                new_ov, new_dom = _eval_true_policy_metrics(deployed, eval_X, eval_domains, eval_r_mat)
                round_overall[s_idx, r] = new_ov
                round_worst_slice[s_idx, r] = min(new_dom.values())

        for r in range(n_rounds + 1):
            per_round_records.append(
                {
                    "strategy": strat,
                    "round": r,
                    "mean_overall_reward": float(np.mean(round_overall[:, r])),
                    "std_overall_reward": float(np.std(round_overall[:, r], ddof=1)),
                    "mean_worst_slice_reward": float(np.mean(round_worst_slice[:, r])),
                    "std_worst_slice_reward": float(np.std(round_worst_slice[:, r], ddof=1)),
                    "bad_deploy_rate": 0.0 if r == 0 else float(np.mean(round_bad_deploy[:, r - 1])),
                }
            )

        summary_rows.append(
            {
                "strategy": strat,
                "final_overall_reward": float(np.mean(round_overall[:, -1])),
                "cumulative_overall_reward": float(np.mean(np.sum(round_overall[:, 1:], axis=1))),
                "final_worst_slice_reward": float(np.mean(round_worst_slice[:, -1])),
                "mean_worst_slice_reward": float(np.mean(round_worst_slice[:, 1:])),
                "bad_deploy_rate_per_round": float(np.mean(round_bad_deploy)),
                "false_promotion_rate": float(total_false_promotes / max(total_bad_candidates, 1)),
                "true_promotion_rate": float(total_true_promotes / max(total_good_candidates, 1)),
                "slice_regression_deploys_per_seed": float(total_slice_regressions / n_seeds),
                "n_seeds": n_seeds,
                "n_rounds": n_rounds,
            }
        )

    payload = {
        "benchmark": "closed_loop",
        "n_rounds": n_rounds,
        "n_per_round": n_per_round,
        "n_seeds": n_seeds,
        "summary": summary_rows,
        "per_round": per_round_records,
    }
    (out_dir / "closed_loop_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "closed_loop_results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    return payload
