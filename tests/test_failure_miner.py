"""Unit tests for closed-loop failure mining, versioning, and SHA-256 verification."""

from pathlib import Path

import pytest

from policyloop.failure_miner import EvalSuite, FailureMiner
from policyloop.schema import DecisionStep, Trajectory


def test_failure_mining_versioning_and_integrity(tmp_path: Path) -> None:
    trajs_r1 = [
        Trajectory(
            trajectory_id="ok-1",
            steps=[DecisionStep(0, [0.1, 0.2], 0, 0.5, 0.9)],
            outcome="success",
        ),
        Trajectory(
            trajectory_id="fail-1",
            steps=[DecisionStep(0, [0.5, -0.2], 1, 0.4, 0.2, metadata={"retrieval_recall": 0.2})],
            outcome="failure",
        ),
        Trajectory(
            trajectory_id="fail-2",
            steps=[DecisionStep(0, [-0.3, 0.8], 2, 0.3, 0.35, metadata={"citation_error": True})],
            outcome="failure",
        ),
    ]

    miner = FailureMiner(reward_threshold=0.5)
    suite_v1 = miner.mine(trajs_r1, version=1)
    assert len(suite_v1.trajectories) == 2
    assert "retrieval_miss" in suite_v1.slices
    assert "citation_drift" in suite_v1.slices

    s1_path, m1_path = suite_v1.save(tmp_path)
    reloaded = EvalSuite.load(s1_path, m1_path)
    assert reloaded.manifest.sha256 == suite_v1.manifest.sha256

    # Version 2 merges v1, deduplicates fail-1, and adds fail-3
    trajs_r2 = [
        trajs_r1[1],
        Trajectory(
            trajectory_id="fail-3",
            steps=[DecisionStep(0, [0.9, 0.1], 0, 0.4, 0.1, metadata={"tool_timeout": True})],
            outcome="failure",
        ),
    ]
    suite_v2 = miner.mine(trajs_r2, version=2, parent_suite=reloaded)
    assert suite_v2.version == 2
    assert suite_v2.manifest.parent_version == 1
    assert suite_v2.manifest.parent_sha256 == reloaded.manifest.sha256
    assert len(suite_v2.trajectories) == 3
    assert "tool_timeout_loop" in suite_v2.slices

    # Tampering with suite file triggers SHA-256 verification error
    s1_path.write_text(s1_path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        EvalSuite.load(s1_path, m1_path)
