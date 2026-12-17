"""Benchmark 1: Contextual RAG Policy Off-Policy Evaluation (DM, IPS, SNIPS, cIPS, Cross-Fitted DR)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from policyloop.estimators import clipped_ips, direct_method, doubly_robust, ips, snips
from policyloop.schema import DecisionStep, LinearSoftmaxPolicy, Trajectory

DOMAINS = [
    "factual_lookup",
    "multi_hop_synthesis",
    "temporal_freshness",
    "ambiguous",
    "out_of_domain",
]
DOMAIN_PROBS = np.array([0.34, 0.24, 0.16, 0.16, 0.10], dtype=np.float64)

# 9 actions = 3 retrievers (BM25, dense, hybrid+rerank) x 3 prompt styles (concise, step_by_step, strict_citation)
NUM_ACTIONS = 9
CONTEXT_DIM = 8  # 5 domain one-hots + [complexity, ambiguity, freshness_need]

_DOMAIN_ACTION_QUALITY = np.array(
    [
        # BM25(c,s,cit), Dense(c,s,cit), Hybrid(c,s,cit)
        [0.78, 0.72, 0.74, 0.75, 0.70, 0.73, 0.80, 0.76, 0.78],  # factual_lookup
        [0.42, 0.50, 0.46, 0.58, 0.74, 0.66, 0.68, 0.86, 0.79],  # multi_hop_synthesis
        [0.52, 0.55, 0.64, 0.48, 0.54, 0.60, 0.64, 0.70, 0.84],  # temporal_freshness
        [0.40, 0.54, 0.48, 0.46, 0.68, 0.58, 0.54, 0.78, 0.72],  # ambiguous
        [0.36, 0.38, 0.68, 0.32, 0.36, 0.66, 0.34, 0.40, 0.78],  # out_of_domain
    ],
    dtype=np.float64,
)

_ACTION_COST = np.array([0.02, 0.04, 0.03, 0.04, 0.06, 0.05, 0.06, 0.09, 0.07], dtype=np.float64)
REWARD_NOISE_STD = 0.14


def sample_rag_contexts(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample N RAG query contexts and domain indices."""
    domains = rng.choice(len(DOMAINS), size=n, p=DOMAIN_PROBS)
    X = np.zeros((n, CONTEXT_DIM), dtype=np.float64)
    X[np.arange(n), domains] = 1.0
    complexity = np.clip(rng.normal(0.35 + 0.15 * (domains == 1) + 0.10 * (domains == 2), 0.2, size=n), 0.0, 1.0)
    ambiguity = np.clip(rng.normal(0.25 + 0.40 * (domains == 3) + 0.25 * (domains == 4), 0.2, size=n), 0.0, 1.0)
    freshness = np.clip(rng.normal(0.20 + 0.50 * (domains == 2), 0.2, size=n), 0.0, 1.0)
    X[:, 5] = complexity
    X[:, 6] = ambiguity
    X[:, 7] = freshness
    return X, domains


def expected_rag_reward_matrix(X: np.ndarray, domains: np.ndarray) -> np.ndarray:
    """Compute true expected reward E[r | x, a] for all (sample, action) pairs.

    Includes strong nonlinear interaction terms so linear ridge DM has realistic misspecification.
    """
    n = X.shape[0]
    base = _DOMAIN_ACTION_QUALITY[domains]
    complexity = X[:, 5:6]
    ambiguity = X[:, 6:7]
    freshness = X[:, 7:8]

    step_bonus = np.array([-0.08, 0.14, 0.00, -0.06, 0.16, 0.02, 0.00, 0.20, 0.04])
    cite_bonus = np.array([-0.10, -0.04, 0.16, -0.08, -0.02, 0.16, -0.06, 0.00, 0.22])
    nonlinear = (
        ((complexity - 0.5) ** 2) * step_bonus[None, :] * 2.2
        + np.sin(np.pi * ambiguity) * cite_bonus[None, :] * 0.85
        + (freshness * complexity) * np.array([-0.12, -0.06, 0.02, -0.10, -0.04, 0.02, 0.0, 0.08, 0.18])[None, :]
    )
    mean_r = np.clip(base + nonlinear - _ACTION_COST[None, :], 0.08, 0.92)
    assert mean_r.shape == (n, NUM_ACTIONS)
    return mean_r


def make_rag_policies() -> tuple[LinearSoftmaxPolicy, LinearSoftmaxPolicy, LinearSoftmaxPolicy]:
    """Return (moderate_overlap_logging, low_overlap_logging, candidate_policy)."""
    # Moderate-overlap logging policy: balanced exploration across retrievers
    w_mod = np.zeros((NUM_ACTIONS, CONTEXT_DIM), dtype=np.float64)
    w_mod[:, :5] = _DOMAIN_ACTION_QUALITY.T * 1.1
    w_mod[0, :5] += 0.30
    w_mod[3, :5] += 0.20
    b_mod = -2.0 * _ACTION_COST

    # Low-overlap logging policy: heavily concentrates on cheap BM25/Dense (actions 0-3), rarely picks Hybrid (6-8)
    w_low = np.zeros((NUM_ACTIONS, CONTEXT_DIM), dtype=np.float64)
    w_low[:, :5] = _DOMAIN_ACTION_QUALITY.T * 0.8
    w_low[0:4, :5] += 1.65
    w_low[6:9, :5] -= 0.75
    b_low = -4.5 * _ACTION_COST

    # Candidate policy routes complex/ambiguous/fresh queries to hybrid + step-by-step/citation
    w_cand = np.zeros((NUM_ACTIONS, CONTEXT_DIM), dtype=np.float64)
    w_cand[:, :5] = _DOMAIN_ACTION_QUALITY.T * 3.6
    w_cand[7, 5] = 1.6
    w_cand[8, 6] = 1.4
    w_cand[8, 7] = 1.8
    b_cand = -1.2 * _ACTION_COST

    log_mod = LinearSoftmaxPolicy(w_mod, b_mod, temperature=1.1, epsilon=0.22, name="rag_log_moderate")
    log_low = LinearSoftmaxPolicy(w_low, b_low, temperature=0.75, epsilon=0.06, name="rag_log_low_overlap")
    cand = LinearSoftmaxPolicy(w_cand, b_cand, temperature=0.75, epsilon=0.04, name="rag_candidate_v2")
    return log_mod, log_low, cand


def _batch_policy_probs(policy: LinearSoftmaxPolicy, X: np.ndarray) -> np.ndarray:
    logits = (X @ policy.weights.T + policy.bias[None, :]) / policy.temperature
    logits = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(logits)
    sm = exps / np.sum(exps, axis=1, keepdims=True)
    probs = (1.0 - policy.epsilon) * sm + policy.epsilon / policy.num_actions
    return probs / np.sum(probs, axis=1, keepdims=True)


def compute_rag_ground_truth(policy: LinearSoftmaxPolicy, n_mc: int = 100_000, seed: int = 2026) -> float:
    """Compute exact ground-truth V(pi) matching the exact observed reward distribution."""
    rng = np.random.default_rng(seed)
    X, domains = sample_rag_contexts(n_mc, rng)
    r_mat = expected_rag_reward_matrix(X, domains)
    probs = _batch_policy_probs(policy, X)
    # Zero-mean Gaussian noise without asymmetric clipping bias (rewards live in [0.08, 0.92] + noise)
    return float(np.mean(np.sum(probs * r_mat, axis=1)))


def generate_rag_trajectories(
    logging_policy: LinearSoftmaxPolicy,
    candidate_policy: LinearSoftmaxPolicy,
    n: int,
    rng: np.random.Generator,
) -> list[Trajectory]:
    """Generate N logged contextual RAG trajectories with precomputed candidate probabilities."""
    X, domains = sample_rag_contexts(n, rng)
    r_mat = expected_rag_reward_matrix(X, domains)
    p0_mat = _batch_policy_probs(logging_policy, X)
    pe_mat = _batch_policy_probs(candidate_policy, X)

    cdf = np.cumsum(p0_mat, axis=1)
    u = rng.random(size=(n, 1))
    actions = np.argmax(u < cdf, axis=1)
    p0_taken = p0_mat[np.arange(n), actions]
    pe_taken = pe_mat[np.arange(n), actions]
    mean_r = r_mat[np.arange(n), actions]
    # Unclipped zero-mean noise so E[r | x, a] == mean_r exactly
    rewards = mean_r + rng.normal(0.0, REWARD_NOISE_STD, size=n)

    trajs: list[Trajectory] = []
    for i in range(n):
        d_name = DOMAINS[int(domains[i])]
        r_val = float(rewards[i])
        tags = [d_name] if r_val < 0.5 else []
        trajs.append(
            Trajectory(
                trajectory_id=f"rag-{i}",
                steps=[
                    DecisionStep(
                        step_index=0,
                        context=X[i].tolist(),
                        action=int(actions[i]),
                        logging_prob=float(p0_taken[i]),
                        reward=r_val,
                        candidate_prob=float(pe_taken[i]),
                        candidate_action_probs=pe_mat[i].tolist(),
                        metadata={"query_type": d_name, "slice": d_name, "token_cost": float(_ACTION_COST[actions[i]])},
                    )
                ],
                outcome="failure" if r_val < 0.5 else "success",
                failure_tags=tags,
                metadata={"slice": d_name, "query_type": d_name},
            )
        )
    return trajs


def run_rag_ope_benchmark(
    out_dir: Path,
    sample_sizes: list[int] | None = None,
    n_trials: int = 30,
    base_seed: int = 1000,
) -> dict[str, Any]:
    """Run Benchmark 1 and save JSON + CSV results."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sizes = sample_sizes or [250, 500, 1000, 2500, 5000, 10000]
    log_mod, log_low, cand = make_rag_policies()

    true_v_cand = compute_rag_ground_truth(cand, n_mc=100_000, seed=2026)
    true_v_mod = compute_rag_ground_truth(log_mod, n_mc=100_000, seed=2027)
    true_v_low = compute_rag_ground_truth(log_low, n_mc=100_000, seed=2028)

    regimes = [("moderate_overlap", log_mod, true_v_mod), ("low_overlap", log_low, true_v_low)]
    est_names = ["dm", "ips", "snips", "cips", "dr"]
    rows: list[dict[str, Any]] = []

    for regime_name, log_pol, true_v_log in regimes:
        for n in sizes:
            metrics: dict[str, dict[str, list[float]]] = {
                e: {"val": [], "cover": [], "width": [], "ess": [], "ess_ratio": []} for e in est_names
            }
            for trial in range(n_trials):
                seed = base_seed + (0 if regime_name == "moderate_overlap" else 10000) + n * 3 + trial
                rng = np.random.default_rng(seed)
                trajs = generate_rag_trajectories(log_pol, cand, n=n, rng=rng)

                results = {
                    "dm": direct_method(trajs, None, model_kind="ridge", n_splits=5, seed=seed),
                    "ips": ips(trajs, None, seed=seed),
                    "snips": snips(trajs, None, seed=seed),
                    "cips": clipped_ips(trajs, None, clip_max=10.0, seed=seed),
                    "dr": doubly_robust(trajs, None, model_kind="ridge", n_splits=5, seed=seed),
                }
                for e, res in results.items():
                    metrics[e]["val"].append(res.value)
                    metrics[e]["cover"].append(1.0 if (res.ci_low <= true_v_cand <= res.ci_high) else 0.0)
                    metrics[e]["width"].append(res.ci_high - res.ci_low)
                    metrics[e]["ess"].append(res.ess)
                    metrics[e]["ess_ratio"].append(res.ess_ratio)

            for e in est_names:
                vals = np.asarray(metrics[e]["val"], dtype=np.float64)
                bias = float(np.mean(vals - true_v_cand))
                rmse = float(np.sqrt(np.mean((vals - true_v_cand) ** 2)))
                coverage = float(np.mean(metrics[e]["cover"]))
                mean_width = float(np.mean(metrics[e]["width"]))
                mean_ess = float(np.mean(metrics[e]["ess"]))
                mean_ess_ratio = float(np.mean(metrics[e]["ess_ratio"]))
                rows.append(
                    {
                        "regime": regime_name,
                        "n": n,
                        "estimator": e,
                        "true_v_candidate": true_v_cand,
                        "true_v_logging": true_v_log,
                        "bias": bias,
                        "rmse": rmse,
                        "ci_coverage_95": coverage,
                        "mean_ci_width": mean_width,
                        "mean_ess": mean_ess,
                        "mean_ess_ratio": mean_ess_ratio,
                        "n_trials": n_trials,
                    }
                )

    payload = {
        "benchmark": "rag_ope",
        "true_v_candidate": true_v_cand,
        "true_v_logging_moderate": true_v_mod,
        "true_v_logging_low": true_v_low,
        "n_trials": n_trials,
        "sample_sizes": sizes,
        "rows": rows,
    }
    (out_dir / "rag_ope_results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    with (out_dir / "rag_ope_results.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return payload
