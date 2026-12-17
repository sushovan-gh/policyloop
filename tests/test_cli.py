"""End-to-end tests for the policyloop CLI."""

import json
from pathlib import Path

import numpy as np

from policyloop.cli import main
from policyloop.schema import (
    DecisionStep,
    LinearSoftmaxPolicy,
    Trajectory,
    evaluate_policy_on_trajectories,
    save_trajectories_jsonl,
)


def test_cli_evaluate_mine_gate(tmp_path: Path, capsys) -> None:
    rng = np.random.default_rng(5)
    base = LinearSoftmaxPolicy(weights=np.zeros((2, 2)), epsilon=0.2, name="base")
    cand = LinearSoftmaxPolicy(weights=np.array([[2.0, 0.0], [-2.0, 0.0]]), epsilon=0.1, name="cand")

    trajs = []
    for i in range(300):
        x = rng.normal(0.0, 1.0, size=2)
        a, p0 = base.sample_action(x, rng)
        r = 0.85 if (x[0] >= 0 and a == 0) or (x[0] < 0 and a == 1) else 0.25
        trajs.append(
            Trajectory(
                trajectory_id=f"cli-{i}",
                steps=[DecisionStep(0, x.tolist(), a, p0, r)],
                outcome="failure" if r < 0.5 else "success",
            )
        )
    annotated = evaluate_policy_on_trajectories(trajs, cand)
    log_path = tmp_path / "logs.jsonl"
    save_trajectories_jsonl(annotated, log_path)

    rc = main(["evaluate", "--logs", str(log_path), "--estimator", "dr"])
    assert rc == 0
    out_eval = json.loads(capsys.readouterr().out)
    assert out_eval["estimator"] == "dr"
    assert out_eval["value"] > 0.6

    suite_dir = tmp_path / "suites"
    rc = main(["mine-failures", "--logs", str(log_path), "--out-dir", str(suite_dir), "--version", "1"])
    assert rc == 0
    out_mine = json.loads(capsys.readouterr().out)
    assert out_mine["manifest"]["total_trajectories"] > 0

    rc = main(
        [
            "gate",
            "--logs",
            str(log_path),
            "--suite",
            str(suite_dir / "suite_v1.jsonl"),
            "--manifest",
            str(suite_dir / "manifest_v1.json"),
            "--estimator",
            "dr",
            "--min-ess",
            "30",
        ]
    )
    assert rc == 0
    out_gate = json.loads(capsys.readouterr().out)
    assert out_gate["decision"] == "PROMOTE"
