"""Unit tests for ReleaseGate decisions and ClosedLoopRunner."""

from pathlib import Path

import numpy as np

from policyloop.closed_loop import ClosedLoopRunner
from policyloop.failure_miner import FailureMiner
from policyloop.gate import GateConfig, ReleaseGate
from policyloop.schema import DecisionStep, LinearSoftmaxPolicy, Trajectory


def _make_env_trajectories(policy: LinearSoftmaxPolicy, n: int, seed: int) -> list[Trajectory]:
    rng = np.random.default_rng(seed)
    trajs = []
    # Action 0 good on normal (x[0] >= 0), Action 1 good on edge slice (x[0] < -0.5)
    for i in range(n):
        x = rng.normal(0.0, 1.0, size=3)
        a, p0 = policy.sample_action(x, rng)
        is_edge = x[0] < -0.5
        if is_edge:
            mean_r = 0.85 if a == 1 else 0.15
        else:
            mean_r = 0.85 if a == 0 else 0.45
        r = float(np.clip(mean_r + rng.normal(0.0, 0.08), 0.0, 1.0))
        tags = ["retrieval_miss"] if is_edge and r < 0.5 else []
        slice_name = "retrieval_miss" if is_edge else "standard"
        trajs.append(
            Trajectory(
                trajectory_id=f"e-{seed}-{i}",
                steps=[DecisionStep(0, x.tolist(), a, p0, r, metadata={"failure_tags": tags, "slice": slice_name})],
                outcome="failure" if r < 0.5 else "success",
                failure_tags=tags,
                metadata={"slice": slice_name},
            )
        )
    return trajs


def test_release_gate_all_four_outcomes() -> None:
    base_pol = LinearSoftmaxPolicy(
        weights=np.zeros((2, 3)), bias=np.array([0.0, 0.0]), temperature=1.0, epsilon=0.2, name="base"
    )
    good_pol = LinearSoftmaxPolicy(
        weights=np.array([[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]]),
        bias=np.array([0.5, -0.5]),
        temperature=0.8,
        epsilon=0.05,
        name="good",
    )
    regress_slice_pol = LinearSoftmaxPolicy(
        weights=np.array([[0.2, 0.0, 0.0], [-0.2, 0.0, 0.0]]),
        bias=np.array([3.5, -3.5]),
        temperature=0.5,
        epsilon=0.02,
        name="regress_slice",
    )
    bad_pol = LinearSoftmaxPolicy(
        weights=np.array([[-2.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
        bias=np.array([-0.5, 0.5]),
        temperature=0.8,
        epsilon=0.05,
        name="bad",
    )

    logs = _make_env_trajectories(base_pol, n=800, seed=1)
    miner = FailureMiner(reward_threshold=0.5)
    suite = miner.mine(logs, version=1)

    gate = ReleaseGate(
        GateConfig(
            estimator="dr",
            min_ess=50.0,
            min_ess_ratio=0.05,
            slice_regression_tolerance=0.02,
            n_bootstrap=300,
            seed=42,
        )
    )

    d_promote = gate.evaluate(logs, good_pol, failure_suite=suite)
    assert d_promote.decision == "PROMOTE"

    d_no_gain = gate.evaluate(logs, bad_pol, failure_suite=None)
    assert d_no_gain.decision == "REJECT_NO_GAIN"

    d_regress = gate.evaluate(logs, regress_slice_pol, failure_suite=suite)
    assert d_regress.decision == "REJECT_REGRESSION"

    strict_support_gate = ReleaseGate(GateConfig(estimator="dr", min_ess=9999.0))
    d_hold = strict_support_gate.evaluate(logs, good_pol, failure_suite=suite)
    assert d_hold.decision == "HOLD_LOW_SUPPORT"


def test_closed_loop_runner(tmp_path: Path) -> None:
    base_pol = LinearSoftmaxPolicy(weights=np.zeros((2, 3)), temperature=1.0, epsilon=0.2, name="base")
    good_pol = LinearSoftmaxPolicy(
        weights=np.array([[2.0, 0.0, 0.0], [-2.0, 0.0, 0.0]]),
        bias=np.array([0.5, -0.5]),
        temperature=0.8,
        epsilon=0.05,
        name="improved_v1",
    )
    runner = ClosedLoopRunner(
        miner=FailureMiner(reward_threshold=0.5),
        gate=ReleaseGate(GateConfig(estimator="dr", min_ess=50.0, n_bootstrap=200, seed=42)),
        suite_dir=tmp_path / "suites",
    )
    next_pol, rec = runner.run_round(
        round_index=1,
        deployed_policy=base_pol,
        collect_fn=lambda pol, r: _make_env_trajectories(pol, n=500, seed=10 + r),
        propose_candidates_fn=lambda pol, logs, suite, r: [good_pol],
    )
    assert next_pol.name == "improved_v1"
    assert rec.decision.decision == "PROMOTE"
    assert (tmp_path / "suites" / "suite_v1.jsonl").exists()
    assert (tmp_path / "suites" / "manifest_v1.json").exists()
