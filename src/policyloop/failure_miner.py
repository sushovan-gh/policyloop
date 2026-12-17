"""Closed-loop failure mining and versioned regression suite management."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

from policyloop.schema import Trajectory, load_trajectories_jsonl, save_trajectories_jsonl


@dataclass
class FailureSlice:
    """A named subset of mined failure trajectories sharing a failure mode or context slice."""

    name: str
    trajectory_ids: list[str]
    count: int
    mean_reward: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "trajectory_ids": list(self.trajectory_ids),
            "count": self.count,
            "mean_reward": self.mean_reward,
        }


@dataclass
class SuiteManifest:
    """Versioned manifest for a mined failure evaluation suite with SHA-256 provenance."""

    version: int
    suite_file: str
    sha256: str
    created_at_utc: str
    total_trajectories: int
    slice_counts: dict[str, int]
    parent_version: int | None = None
    parent_sha256: str | None = None
    source_log_count: int = 0
    reward_threshold: float = 0.5
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "suite_file": self.suite_file,
            "sha256": self.sha256,
            "created_at_utc": self.created_at_utc,
            "total_trajectories": self.total_trajectories,
            "slice_counts": dict(self.slice_counts),
            "parent_version": self.parent_version,
            "parent_sha256": self.parent_sha256,
            "source_log_count": self.source_log_count,
            "reward_threshold": self.reward_threshold,
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SuiteManifest:
        return cls(
            version=int(data["version"]),
            suite_file=str(data["suite_file"]),
            sha256=str(data["sha256"]),
            created_at_utc=str(data["created_at_utc"]),
            total_trajectories=int(data["total_trajectories"]),
            slice_counts={str(k): int(v) for k, v in data["slice_counts"].items()},
            parent_version=None if data.get("parent_version") is None else int(data["parent_version"]),
            parent_sha256=None if data.get("parent_sha256") is None else str(data["parent_sha256"]),
            source_log_count=int(data.get("source_log_count", 0)),
            reward_threshold=float(data.get("reward_threshold", 0.5)),
            metadata=dict(data.get("metadata", {})),
        )


@dataclass
class EvalSuite:
    """In-memory representation of a versioned failure evaluation suite."""

    version: int
    trajectories: list[Trajectory]
    slices: dict[str, list[Trajectory]]
    manifest: SuiteManifest

    def save(self, out_dir: str | Path) -> tuple[Path, Path]:
        """Write suite_v{N}.jsonl and manifest_v{N}.json with verified SHA-256 hash."""
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        suite_filename = f"suite_v{self.version}.jsonl"
        suite_path = out_path / suite_filename
        save_trajectories_jsonl(self.trajectories, suite_path)

        digest = hashlib.sha256(suite_path.read_bytes()).hexdigest()
        self.manifest.suite_file = suite_filename
        self.manifest.sha256 = digest

        manifest_path = out_path / f"manifest_v{self.version}.json"
        manifest_path.write_text(json.dumps(self.manifest.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return suite_path, manifest_path

    @classmethod
    def load(cls, suite_path: str | Path, manifest_path: str | Path | None = None) -> EvalSuite:
        """Load an evaluation suite from JSONL and optional manifest JSON."""
        s_path = Path(suite_path)
        trajectories = load_trajectories_jsonl(s_path)
        digest = hashlib.sha256(s_path.read_bytes()).hexdigest()

        if manifest_path is not None and Path(manifest_path).exists():
            manifest = SuiteManifest.from_dict(json.loads(Path(manifest_path).read_text(encoding="utf-8")))
            if manifest.sha256 != digest:
                raise ValueError(
                    f"Suite SHA-256 mismatch: manifest has {manifest.sha256}, file has {digest}"
                )
        else:
            slice_counts: dict[str, int] = defaultdict(int)
            for t in trajectories:
                for tag in t.failure_tags or ["untagged_failure"]:
                    slice_counts[tag] += 1
            manifest = SuiteManifest(
                version=1,
                suite_file=s_path.name,
                sha256=digest,
                created_at_utc=datetime.now(timezone.utc).isoformat(),
                total_trajectories=len(trajectories),
                slice_counts=dict(slice_counts),
            )

        slices: dict[str, list[Trajectory]] = defaultdict(list)
        for traj in trajectories:
            tags = traj.failure_tags if traj.failure_tags else ["low_reward_tail"]
            for tag in tags:
                slices[tag].append(traj)
        return cls(version=manifest.version, trajectories=trajectories, slices=dict(slices), manifest=manifest)


class FailureMiner:
    """Mines production failures and edge cases into deduplicated, versioned evaluation suites."""

    def __init__(
        self,
        reward_threshold: float = 0.5,
        max_cost_per_reward: float | None = None,
        max_per_slice: int = 500,
    ) -> None:
        self.reward_threshold = float(reward_threshold)
        self.max_cost_per_reward = max_cost_per_reward
        self.max_per_slice = int(max_per_slice)

    def _infer_failure_tags(self, traj: Trajectory) -> list[str]:
        """Collect explicit failure tags and derive heuristic slice tags from step/trajectory metadata."""
        tags: set[str] = set(traj.failure_tags)
        for step in traj.steps:
            for tag in step.metadata.get("failure_tags", []):
                tags.add(str(tag))
            if step.metadata.get("retrieval_recall", 1.0) < 0.4:
                tags.add("retrieval_miss")
            if step.metadata.get("context_truncated", False):
                tags.add("long_context_truncation")
            if step.metadata.get("tool_timeout", False):
                tags.add("tool_timeout_loop")
            if step.metadata.get("citation_error", False):
                tags.add("citation_drift")
            qtype = step.metadata.get("query_type")
            if qtype == "ambiguous" and traj.total_reward < self.reward_threshold:
                tags.add("ambiguous_query")

        if not tags:
            if self.max_cost_per_reward is not None:
                cost = sum(float(s.metadata.get("token_cost", 0.0)) for s in traj.steps)
                if cost / max(traj.total_reward, 0.05) > self.max_cost_per_reward:
                    tags.add("high_cost_low_utility")
        if not tags:
            tags.add("low_reward_tail")
        return sorted(tags)

    def is_failure(self, traj: Trajectory) -> bool:
        """Return True if a trajectory qualifies as a failure or edge case worth mining."""
        if traj.outcome == "failure":
            return True
        if traj.failure_tags:
            return True
        if traj.total_reward < self.reward_threshold:
            return True
        if self.max_cost_per_reward is not None:
            cost = sum(float(s.metadata.get("token_cost", 0.0)) for s in traj.steps)
            if cost / max(traj.total_reward, 0.05) > self.max_cost_per_reward:
                return True
        for step in traj.steps:
            if step.metadata.get("failure_tags"):
                return True
        return False

    @staticmethod
    def _dedup_key(traj: Trajectory) -> str:
        """Stable content signature for deduplicating identical context-action failure cases."""
        s0 = traj.steps[0]
        rounded = [round(float(x), 3) for x in s0.context]
        payload = f"{traj.trajectory_id}|{s0.action}|{rounded}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def mine(
        self,
        trajectories: Sequence[Trajectory],
        version: int = 1,
        parent_suite: EvalSuite | None = None,
    ) -> EvalSuite:
        """Mine failure trajectories, merge with optional parent suite, and return a versioned EvalSuite."""
        merged: list[Trajectory] = []
        seen_ids: set[str] = set()
        seen_keys: set[str] = set()

        if parent_suite is not None:
            for traj in parent_suite.trajectories:
                seen_ids.add(traj.trajectory_id)
                seen_keys.add(self._dedup_key(traj))
                merged.append(traj)

        for traj in trajectories:
            if not self.is_failure(traj):
                continue
            key = self._dedup_key(traj)
            if traj.trajectory_id in seen_ids or key in seen_keys:
                continue
            tags = self._infer_failure_tags(traj)
            tagged = Trajectory(
                trajectory_id=traj.trajectory_id,
                steps=traj.steps,
                discount=traj.discount,
                outcome="failure" if traj.total_reward < self.reward_threshold else traj.outcome,
                failure_tags=tags,
                metadata=dict(traj.metadata),
            )
            seen_ids.add(tagged.trajectory_id)
            seen_keys.add(key)
            merged.append(tagged)

        # Group into slices with per-slice cap (keeping lowest-reward / most recent cases up to cap)
        slice_map: dict[str, list[Trajectory]] = defaultdict(list)
        for traj in merged:
            for tag in traj.failure_tags or ["low_reward_tail"]:
                slice_map[tag].append(traj)

        capped_ids: set[str] = set()
        final_slices: dict[str, list[Trajectory]] = {}
        for tag, items in sorted(slice_map.items()):
            if len(items) > self.max_per_slice:
                # Retain worst-reward cases first
                items = sorted(items, key=lambda t: t.total_reward)[: self.max_per_slice]
            final_slices[tag] = items
            for item in items:
                capped_ids.add(item.trajectory_id)

        final_trajs = [t for t in merged if t.trajectory_id in capped_ids]
        serialized = "".join(json.dumps(t.to_dict(), sort_keys=True) + "\n" for t in final_trajs)
        digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()

        manifest = SuiteManifest(
            version=version,
            suite_file=f"suite_v{version}.jsonl",
            sha256=digest,
            created_at_utc=datetime.now(timezone.utc).isoformat(),
            total_trajectories=len(final_trajs),
            slice_counts={k: len(v) for k, v in final_slices.items()},
            parent_version=None if parent_suite is None else parent_suite.version,
            parent_sha256=None if parent_suite is None else parent_suite.manifest.sha256,
            source_log_count=len(trajectories),
            reward_threshold=self.reward_threshold,
        )
        return EvalSuite(
            version=version,
            trajectories=final_trajs,
            slices=final_slices,
            manifest=manifest,
        )
