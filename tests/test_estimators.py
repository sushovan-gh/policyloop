"""Unit tests verifying statistical correctness of contextual and multi-step OPE estimators."""

import numpy as np

from policyloop.estimators import (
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
from policyloop.schema import (
    DecisionStep,
    LinearSoftmaxPolicy,
    Trajectory,
    evaluate_policy_on_trajectories,
)


def _generate_contextual_dataset(n: int = 2000, seed: int = 123):
    rng = np.random.default_rng(seed)
    d, k = 4, 4
    true_w = np.array(
        [
            [0.6, -0.3, 0.2, 0.1],
            [-0.4, 0.7, 0.1, -0.2],
            [0.2, 0.1, 0.6, 0.4],
            [-0.1, -0.2, -0.3, 0.8],
        ]
    )
    true_b = np.array([0.5, 0.55, 0.45, 0.6])
    log_pol = LinearSoftmaxPolicy(weights=0.4 * true_w, bias=np.zeros(k), temperature=1.2, epsilon=0.2, name="pi0")
    cand_pol = LinearSoftmaxPolicy(weights=1.4 * true_w, bias=true_b, temperature=0.8, epsilon=0.05, name="pie")

    trajs = []
    for i in range(n):
        x = rng.normal(0.0, 1.0, size=d)
        a, p0 = log_pol.sample_action(x, rng)
        mean_r = float(true_w[a] @ x + true_b[a])
        r = float(mean_r + rng.normal(0.0, 0.25))
        trajs.append(
            Trajectory(
                trajectory_id=f"c-{i}",
                steps=[DecisionStep(step_index=0, context=x.tolist(), action=a, logging_prob=p0, reward=r)],
            )
        )

    # Monte Carlo ground truth for V(pi_e)
    mc_x = rng.normal(0.0, 1.0, size=(30000, d))
    true_vals = []
    for x in mc_x:
        probs = cand_pol.action_probs(x)
        means = true_w @ x + true_b
        true_vals.append(float(np.dot(probs, means)))
    true_v = float(np.mean(true_vals))
    return trajs, cand_pol, true_v


def test_contextual_estimators_converge_to_ground_truth() -> None:
    trajs, cand_pol, true_v = _generate_contextual_dataset(n=2500, seed=42)

    res_dm = direct_method(trajs, cand_pol, model_kind="ridge", seed=42)
    res_ips = ips(trajs, cand_pol, seed=42)
    res_snips = snips(trajs, cand_pol, seed=42)
    res_cips = clipped_ips(trajs, cand_pol, clip_max=10.0, seed=42)
    res_dr = doubly_robust(trajs, cand_pol, model_kind="ridge", seed=42)

    for res in (res_dm, res_ips, res_snips, res_cips, res_dr):
        assert abs(res.value - true_v) < 0.08, f"{res.estimator}: {res.value} vs {true_v}"
        assert res.ci_low < res.ci_high
        assert res.ess > 100.0

    # Cross-fitted DR should have substantially lower standard error than plain IPS
    assert res_dr.std_error < res_ips.std_error

    # Precomputed candidate probs mode (candidate_policy=None) matches live policy mode
    annotated = evaluate_policy_on_trajectories(trajs[:300], cand_pol)
    dr_live = doubly_robust(trajs[:300], cand_pol, seed=7)
    dr_pre = doubly_robust(annotated, None, seed=7)
    assert np.isclose(dr_live.value, dr_pre.value, atol=1e-9)


def test_multistep_estimators_converge_to_ground_truth() -> None:
    rng = np.random.default_rng(99)
    d, k, horizon = 3, 3, 3
    w_r = np.array([[0.4, 0.2, -0.1], [-0.2, 0.5, 0.3], [0.1, -0.1, 0.4]])
    log_pol = LinearSoftmaxPolicy(weights=0.3 * w_r, temperature=1.3, epsilon=0.25, name="log_ms")
    cand_pol = LinearSoftmaxPolicy(weights=1.1 * w_r, temperature=0.9, epsilon=0.1, name="cand_ms")

    def rollout(policy, n_ep: int, r_rng: np.random.Generator) -> list[Trajectory]:
        out = []
        for i in range(n_ep):
            s = r_rng.normal(0.0, 1.0, size=d)
            steps = []
            for t in range(horizon):
                a, p = policy.sample_action(s, r_rng)
                r = float(0.5 + w_r[a] @ s + r_rng.normal(0.0, 0.2))
                steps.append(DecisionStep(step_index=t, context=s.tolist(), action=a, logging_prob=p, reward=r))
                s = 0.6 * s + 0.3 * w_r[a] + r_rng.normal(0.0, 0.3, size=d)
            out.append(Trajectory(trajectory_id=f"ms-{i}", steps=steps, discount=0.95))
        return out

    trajs = rollout(log_pol, 2000, rng)
    mc_trajs = rollout(cand_pol, 15000, np.random.default_rng(1001))
    true_v = float(np.mean([t.total_reward for t in mc_trajs]))

    r_tips = trajectory_ips(trajs, cand_pol)
    r_pdis = pdis(trajs, cand_pol)
    r_wpdis = wpdis(trajs, cand_pol)
    r_sdr = step_doubly_robust(trajs, cand_pol, model_kind="ridge", seed=42)

    for res in (r_tips, r_pdis, r_wpdis, r_sdr):
        assert abs(res.value - true_v) < 0.15, f"{res.estimator}: {res.value} vs {true_v}"
    assert r_sdr.std_error < r_tips.std_error
