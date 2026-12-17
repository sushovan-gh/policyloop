"""Unit tests for schema, policies, and JSONL serialization."""

from pathlib import Path

import numpy as np
import pytest

from policyloop.schema import (
    DecisionStep,
    EpsilonGreedyPolicy,
    LinearSoftmaxPolicy,
    Trajectory,
    UniformPolicy,
    evaluate_policy_on_trajectories,
    load_trajectories_jsonl,
    save_trajectories_jsonl,
)


def test_decision_step_validation() -> None:
    with pytest.raises(ValueError):
        DecisionStep(step_index=0, context=[1.0], action=0, logging_prob=0.0, reward=1.0)
    with pytest.raises(ValueError):
        DecisionStep(step_index=0, context=[1.0], action=-1, logging_prob=0.5, reward=1.0)


def test_trajectory_discounted_return() -> None:
    steps = [
        DecisionStep(step_index=0, context=[0.1, 0.2], action=0, logging_prob=0.5, reward=1.0),
        DecisionStep(step_index=1, context=[0.3, 0.4], action=1, logging_prob=0.5, reward=2.0),
        DecisionStep(step_index=2, context=[0.5, 0.6], action=0, logging_prob=0.5, reward=4.0),
    ]
    traj = Trajectory(trajectory_id="t1", steps=steps, discount=0.5)
    assert traj.horizon == 3
    assert not traj.is_contextual
    assert np.isclose(traj.total_reward, 1.0 + 0.5 * 2.0 + 0.25 * 4.0)


def test_policies_and_serialization(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    w = np.array([[1.0, -0.5], [-0.2, 0.8], [0.3, 0.3]])
    pol = LinearSoftmaxPolicy(weights=w, temperature=0.8, epsilon=0.1, name="cand")
    u_pol = UniformPolicy(num_actions=3)
    eg_pol = EpsilonGreedyPolicy(score_fn=lambda x: w @ x, num_actions=3, epsilon=0.15)

    x = np.array([0.5, -1.0])
    for p in (pol, u_pol, eg_pol):
        probs = p.action_probs(x)
        assert probs.shape == (3,)
        assert np.isclose(np.sum(probs), 1.0)
        assert np.all(probs >= 0.0)
        a, prob = p.sample_action(x, rng)
        assert 0 <= a < 3
        assert np.isclose(prob, probs[a])

    traj = Trajectory(
        trajectory_id="rag-001",
        steps=[DecisionStep(step_index=0, context=[0.5, -1.0], action=1, logging_prob=1 / 3, reward=0.8)],
        failure_tags=["citation_drift"],
    )
    annotated = evaluate_policy_on_trajectories([traj], pol)
    assert annotated[0].steps[0].candidate_prob is not None
    assert annotated[0].steps[0].candidate_action_probs is not None

    out = tmp_path / "logs.jsonl"
    save_trajectories_jsonl(annotated, out)
    loaded = load_trajectories_jsonl(out)
    assert len(loaded) == 1
    assert loaded[0].trajectory_id == "rag-001"
    assert loaded[0].failure_tags == ["citation_drift"]
    assert np.isclose(loaded[0].steps[0].candidate_prob or 0.0, pol.prob(x, 1))
