"""End-to-end closed-loop policy evaluation, failure mining, and gated promotion runner."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from policyloop.failure_miner import EvalSuite, FailureMiner
from policyloop.gate import GateDecision, ReleaseGate
from policyloop.schema import Policy, Trajectory


@dataclass
class RoundRecord:
    """Telemetry record for a single closed-loop deployment round."""

    round_index: int
    deployed_policy_before: str
    candidate_policy: str
    deployed_policy_after: str
    decision: GateDecision
    logged_mean_reward: float
    mined_suite_version: int
    mined_suite_size: int
    slice_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "round_index": self.round_index,
            "deployed_policy_before": self.deployed_policy_before,
            "candidate_policy": self.candidate_policy,
            "deployed_policy_after": self.deployed_policy_after,
            "decision": self.decision.to_dict(),
            "logged_mean_reward": self.logged_mean_reward,
            "mined_suite_version": self.mined_suite_version,
            "mined_suite_size": self.mined_suite_size,
            "slice_counts": dict(self.slice_counts),
        }


class ClosedLoopRunner:
    """Orchestrates iterative deploy -> log -> mine failures -> gate -> promote cycles."""

    def __init__(
        self,
        miner: FailureMiner,
        gate: ReleaseGate,
        suite_dir: str | Path | None = None,
    ) -> None:
        self.miner = miner
        self.gate = gate
        self.suite_dir = None if suite_dir is None else Path(suite_dir)
        self.current_suite: EvalSuite | None = None
        self.history: list[RoundRecord] = []

    def run_round(
        self,
        round_index: int,
        deployed_policy: Policy,
        collect_fn: Callable[[Policy, int], Sequence[Trajectory]],
        propose_candidates_fn: Callable[[Policy, Sequence[Trajectory], EvalSuite | None, int], Sequence[Policy]],
    ) -> tuple[Policy, RoundRecord]:
        """Execute one closed-loop round and return (next_deployed_policy, RoundRecord)."""
        logged = list(collect_fn(deployed_policy, round_index))
        logged_mean = float(np.mean([t.total_reward for t in logged]))

        next_version = 1 if self.current_suite is None else self.current_suite.version + 1
        self.current_suite = self.miner.mine(
            logged,
            version=next_version,
            parent_suite=self.current_suite,
        )
        if self.suite_dir is not None:
            self.current_suite.save(self.suite_dir)

        candidates = list(propose_candidates_fn(deployed_policy, logged, self.current_suite, round_index))
        if not candidates:
            raise ValueError("propose_candidates_fn must return at least one candidate policy")

        decisions: list[tuple[Policy, GateDecision]] = []
        for cand in candidates:
            dec = self.gate.evaluate(
                logged_trajectories=logged,
                candidate_policy=cand,
                failure_suite=self.current_suite,
            )
            decisions.append((cand, dec))

        promoted = [(c, d) for c, d in decisions if d.decision == "PROMOTE"]
        if promoted:
            best_cand, best_dec = max(promoted, key=lambda pair: pair[1].overall_ci_low)
            next_policy = best_cand
        else:
            best_cand, best_dec = max(decisions, key=lambda pair: pair[1].overall_delta)
            next_policy = deployed_policy

        record = RoundRecord(
            round_index=round_index,
            deployed_policy_before=deployed_policy.name,
            candidate_policy=best_cand.name,
            deployed_policy_after=next_policy.name,
            decision=best_dec,
            logged_mean_reward=logged_mean,
            mined_suite_version=self.current_suite.version,
            mined_suite_size=len(self.current_suite.trajectories),
            slice_counts=dict(self.current_suite.manifest.slice_counts),
        )
        self.history.append(record)
        return next_policy, record
