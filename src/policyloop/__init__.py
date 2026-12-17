"""PolicyLoop: Closed-Loop Off-Policy Evaluation and Failure-Mined Release Gating."""

from policyloop.closed_loop import ClosedLoopRunner, RoundRecord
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
from policyloop.failure_miner import EvalSuite, FailureMiner, FailureSlice, SuiteManifest
from policyloop.gate import GateConfig, GateDecision, ReleaseGate, SliceGateResult
from policyloop.reward_model import CrossFittedRewardModel, CrossFittedStepQModel
from policyloop.schema import (
    DecisionStep,
    EpsilonGreedyPolicy,
    LinearSoftmaxPolicy,
    Policy,
    Trajectory,
    UniformPolicy,
    evaluate_policy_on_trajectories,
    load_trajectories_jsonl,
    save_trajectories_jsonl,
)
from policyloop.uncertainty import (
    WeightDiagnostics,
    asymptotic_ci,
    bootstrap_ci,
    compute_weight_diagnostics,
    paired_improvement_ci,
    snips_asymptotic_ci,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "DecisionStep",
    "Trajectory",
    "Policy",
    "LinearSoftmaxPolicy",
    "EpsilonGreedyPolicy",
    "UniformPolicy",
    "evaluate_policy_on_trajectories",
    "save_trajectories_jsonl",
    "load_trajectories_jsonl",
    "CrossFittedRewardModel",
    "CrossFittedStepQModel",
    "EstimateResult",
    "direct_method",
    "ips",
    "snips",
    "clipped_ips",
    "doubly_robust",
    "trajectory_ips",
    "pdis",
    "wpdis",
    "step_doubly_robust",
    "WeightDiagnostics",
    "compute_weight_diagnostics",
    "asymptotic_ci",
    "snips_asymptotic_ci",
    "bootstrap_ci",
    "paired_improvement_ci",
    "FailureSlice",
    "SuiteManifest",
    "EvalSuite",
    "FailureMiner",
    "GateConfig",
    "SliceGateResult",
    "GateDecision",
    "ReleaseGate",
    "RoundRecord",
    "ClosedLoopRunner",
]
