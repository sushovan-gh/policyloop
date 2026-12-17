"""Core data structures, policy abstractions, and JSONL serialization for PolicyLoop."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence, runtime_checkable

import numpy as np


@dataclass
class DecisionStep:
    """A single decision step in a contextual or multi-step agent/RAG trajectory.

    Attributes:
        step_index: Zero-based step index within the trajectory.
        context: Numeric feature representation of the state/query context.
        action: Discrete action ID chosen by the logging policy (e.g., prompt/retriever/model config).
        logging_prob: Propensity score pi_0(action | context) under the logging policy (> 0).
        reward: Observed scalar reward at this step.
        candidate_prob: Optional precomputed pi_e(action | context) under a candidate policy.
        candidate_action_probs: Optional full action probability vector pi_e(. | context).
        metadata: Arbitrary step metadata (e.g., query_type, latency_ms, token_cost, failure_tags).
    """

    step_index: int
    context: list[float]
    action: int
    logging_prob: float
    reward: float
    candidate_prob: float | None = None
    candidate_action_probs: list[float] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.logging_prob <= 0.0 or self.logging_prob > 1.0 + 1e-9:
            raise ValueError(f"logging_prob must be in (0, 1], got {self.logging_prob}")
        if self.candidate_prob is not None and (self.candidate_prob < 0.0 or self.candidate_prob > 1.0 + 1e-9):
            raise ValueError(f"candidate_prob must be in [0, 1], got {self.candidate_prob}")
        if self.action < 0:
            raise ValueError(f"action must be non-negative, got {self.action}")

    def context_array(self) -> np.ndarray:
        """Return context features as a 1D float64 NumPy array."""
        return np.asarray(self.context, dtype=np.float64)

    def to_dict(self) -> dict[str, Any]:
        """Serialize step to a JSON-compatible dictionary."""
        return {
            "step_index": self.step_index,
            "context": [float(x) for x in self.context],
            "action": int(self.action),
            "logging_prob": float(self.logging_prob),
            "reward": float(self.reward),
            "candidate_prob": None if self.candidate_prob is None else float(self.candidate_prob),
            "candidate_action_probs": (
                None if self.candidate_action_probs is None else [float(p) for p in self.candidate_action_probs]
            ),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DecisionStep:
        """Deserialize step from a dictionary."""
        return cls(
            step_index=int(data["step_index"]),
            context=[float(x) for x in data["context"]],
            action=int(data["action"]),
            logging_prob=float(data["logging_prob"]),
            reward=float(data["reward"]),
            candidate_prob=None if data.get("candidate_prob") is None else float(data["candidate_prob"]),
            candidate_action_probs=(
                None
                if data.get("candidate_action_probs") is None
                else [float(p) for p in data["candidate_action_probs"]]
            ),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class Trajectory:
    """Episode-level sequence of decision steps for contextual RAG or multi-step agents."""

    trajectory_id: str
    steps: list[DecisionStep]
    discount: float = 1.0
    outcome: str = "success"
    failure_tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.steps:
            raise ValueError("Trajectory must contain at least one DecisionStep")
        if not (0.0 < self.discount <= 1.0):
            raise ValueError(f"discount must be in (0, 1], got {self.discount}")

    @property
    def horizon(self) -> int:
        """Number of decision steps in the trajectory."""
        return len(self.steps)

    @property
    def is_contextual(self) -> bool:
        """True if this trajectory is a single-step contextual bandit episode."""
        return len(self.steps) == 1

    @property
    def total_reward(self) -> float:
        """Discounted cumulative return sum_{t=0}^{H-1} gamma^t r_t."""
        total = 0.0
        g = 1.0
        for step in self.steps:
            total += g * step.reward
            g *= self.discount
        return float(total)

    def to_dict(self) -> dict[str, Any]:
        """Serialize trajectory to a JSON-compatible dictionary."""
        return {
            "trajectory_id": self.trajectory_id,
            "steps": [s.to_dict() for s in self.steps],
            "discount": float(self.discount),
            "outcome": self.outcome,
            "failure_tags": list(self.failure_tags),
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Trajectory:
        """Deserialize trajectory from a dictionary."""
        return cls(
            trajectory_id=str(data["trajectory_id"]),
            steps=[DecisionStep.from_dict(s) for s in data["steps"]],
            discount=float(data.get("discount", 1.0)),
            outcome=str(data.get("outcome", "success")),
            failure_tags=[str(t) for t in data.get("failure_tags", [])],
            metadata=dict(data.get("metadata", {})),
        )


@runtime_checkable
class Policy(Protocol):
    """Protocol for stochastic contextual/sequential policies pi(a | s)."""

    name: str
    num_actions: int

    def action_probs(self, context: np.ndarray) -> np.ndarray:
        """Return probability distribution over all actions for a single context vector."""
        ...

    def prob(self, context: np.ndarray, action: int) -> float:
        """Return probability pi(action | context)."""
        ...

    def sample_action(self, context: np.ndarray, rng: np.random.Generator) -> tuple[int, float]:
        """Sample an action and return (action, propensity)."""
        ...


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)


class UniformPolicy:
    """Uniform random exploration policy over num_actions discrete actions."""

    def __init__(self, num_actions: int, name: str = "uniform") -> None:
        if num_actions <= 0:
            raise ValueError("num_actions must be positive")
        self.num_actions = num_actions
        self.name = name
        self._probs = np.full(num_actions, 1.0 / num_actions, dtype=np.float64)

    def action_probs(self, context: np.ndarray) -> np.ndarray:
        return self._probs.copy()

    def prob(self, context: np.ndarray, action: int) -> float:
        return float(self._probs[action])

    def sample_action(self, context: np.ndarray, rng: np.random.Generator) -> tuple[int, float]:
        a = int(rng.integers(0, self.num_actions))
        return a, float(self._probs[a])


class LinearSoftmaxPolicy:
    """Contextual softmax routing policy with optional epsilon-uniform exploration floor.

    pi(a | x) = (1 - epsilon) * softmax((W @ x + b) / temperature)_a + epsilon / K.
    """

    def __init__(
        self,
        weights: np.ndarray,
        bias: np.ndarray | None = None,
        temperature: float = 1.0,
        epsilon: float = 0.05,
        name: str = "linear_softmax",
    ) -> None:
        self.weights = np.asarray(weights, dtype=np.float64)
        if self.weights.ndim != 2:
            raise ValueError("weights must have shape (num_actions, context_dim)")
        self.num_actions, self.context_dim = self.weights.shape
        self.bias = np.zeros(self.num_actions, dtype=np.float64) if bias is None else np.asarray(bias, dtype=np.float64)
        if self.bias.shape != (self.num_actions,):
            raise ValueError(f"bias must have shape ({self.num_actions},), got {self.bias.shape}")
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if not (0.0 <= epsilon <= 1.0):
            raise ValueError("epsilon must be in [0, 1]")
        self.temperature = float(temperature)
        self.epsilon = float(epsilon)
        self.name = name

    def action_probs(self, context: np.ndarray) -> np.ndarray:
        x = np.asarray(context, dtype=np.float64)
        logits = (self.weights @ x + self.bias) / self.temperature
        probs = (1.0 - self.epsilon) * _softmax(logits) + self.epsilon / self.num_actions
        probs = np.clip(probs, 0.0, 1.0)
        return probs / np.sum(probs)

    def prob(self, context: np.ndarray, action: int) -> float:
        return float(self.action_probs(context)[action])

    def sample_action(self, context: np.ndarray, rng: np.random.Generator) -> tuple[int, float]:
        probs = self.action_probs(context)
        action = int(rng.choice(self.num_actions, p=probs))
        return action, float(probs[action])


class EpsilonGreedyPolicy:
    """Epsilon-greedy policy wrapping an arbitrary action scoring function."""

    def __init__(
        self,
        score_fn: Callable[[np.ndarray], np.ndarray],
        num_actions: int,
        epsilon: float = 0.1,
        name: str = "epsilon_greedy",
    ) -> None:
        if num_actions <= 0:
            raise ValueError("num_actions must be positive")
        if not (0.0 <= epsilon <= 1.0):
            raise ValueError("epsilon must be in [0, 1]")
        self.score_fn = score_fn
        self.num_actions = num_actions
        self.epsilon = float(epsilon)
        self.name = name

    def action_probs(self, context: np.ndarray) -> np.ndarray:
        scores = np.asarray(self.score_fn(np.asarray(context, dtype=np.float64)), dtype=np.float64)
        if scores.shape != (self.num_actions,):
            raise ValueError(f"score_fn must return shape ({self.num_actions},), got {scores.shape}")
        best = int(np.argmax(scores))
        probs = np.full(self.num_actions, self.epsilon / self.num_actions, dtype=np.float64)
        probs[best] += 1.0 - self.epsilon
        return probs

    def prob(self, context: np.ndarray, action: int) -> float:
        return float(self.action_probs(context)[action])

    def sample_action(self, context: np.ndarray, rng: np.random.Generator) -> tuple[int, float]:
        probs = self.action_probs(context)
        action = int(rng.choice(self.num_actions, p=probs))
        return action, float(probs[action])


def evaluate_policy_on_trajectories(
    trajectories: Sequence[Trajectory],
    candidate_policy: Policy,
) -> list[Trajectory]:
    """Return a copy of trajectories with candidate_prob and candidate_action_probs populated."""
    annotated: list[Trajectory] = []
    for traj in trajectories:
        new_steps: list[DecisionStep] = []
        for step in traj.steps:
            probs = candidate_policy.action_probs(step.context_array())
            new_steps.append(
                DecisionStep(
                    step_index=step.step_index,
                    context=list(step.context),
                    action=step.action,
                    logging_prob=step.logging_prob,
                    reward=step.reward,
                    candidate_prob=float(probs[step.action]),
                    candidate_action_probs=[float(p) for p in probs],
                    metadata=dict(step.metadata),
                )
            )
        annotated.append(
            Trajectory(
                trajectory_id=traj.trajectory_id,
                steps=new_steps,
                discount=traj.discount,
                outcome=traj.outcome,
                failure_tags=list(traj.failure_tags),
                metadata=dict(traj.metadata),
            )
        )
    return annotated


def save_trajectories_jsonl(trajectories: Sequence[Trajectory], path: str | Path) -> Path:
    """Write trajectories to a JSON Lines file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for traj in trajectories:
            fh.write(json.dumps(traj.to_dict(), sort_keys=True) + "\n")
    return out_path


def load_trajectories_jsonl(path: str | Path) -> list[Trajectory]:
    """Load trajectories from a JSON Lines file."""
    in_path = Path(path)
    trajectories: list[Trajectory] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if not stripped:
                continue
            trajectories.append(Trajectory.from_dict(json.loads(stripped)))
    return trajectories
