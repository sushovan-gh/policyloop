"""Command-line interface for PolicyLoop."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

from policyloop.estimators import (
    clipped_ips,
    direct_method,
    doubly_robust,
    ips,
    pdis,
    snips,
    trajectory_ips,
    wpdis,
)
from policyloop.failure_miner import EvalSuite, FailureMiner
from policyloop.gate import GateConfig, ReleaseGate
from policyloop.schema import load_trajectories_jsonl


def _cmd_evaluate(args: argparse.Namespace) -> int:
    trajs = load_trajectories_jsonl(args.logs)
    est_name = args.estimator.lower()
    if est_name == "dm":
        res = direct_method(trajs, model_kind=args.model_kind, alpha=args.alpha, ci_method=args.ci_method)
    elif est_name == "ips":
        res = ips(trajs, alpha=args.alpha, ci_method=args.ci_method)
    elif est_name == "snips":
        res = snips(trajs, alpha=args.alpha, ci_method=args.ci_method)
    elif est_name == "cips":
        res = clipped_ips(trajs, clip_max=args.clip_max if args.clip_max is not None else 10.0, alpha=args.alpha, ci_method=args.ci_method)
    elif est_name == "dr":
        res = doubly_robust(
            trajs,
            model_kind=args.model_kind,
            clip_max=args.clip_max if (args.clip_max is not None and args.clip_max > 0) else None,
            alpha=args.alpha,
            ci_method=args.ci_method,
        )
    elif est_name == "trajectory_ips":
        res = trajectory_ips(trajs, alpha=args.alpha, ci_method=args.ci_method)
    elif est_name == "pdis":
        res = pdis(trajs, alpha=args.alpha, ci_method=args.ci_method)
    elif est_name == "wpdis":
        res = wpdis(trajs, alpha=args.alpha, ci_method=args.ci_method)
    else:
        print(f"Unknown estimator: {args.estimator}", file=sys.stderr)
        return 2

    print(json.dumps(res.to_summary_dict(), indent=2, sort_keys=True))
    return 0


def _cmd_mine_failures(args: argparse.Namespace) -> int:
    trajs = load_trajectories_jsonl(args.logs)
    parent = None
    if args.parent_suite:
        parent = EvalSuite.load(args.parent_suite, args.parent_manifest)
    miner = FailureMiner(reward_threshold=args.reward_threshold, max_per_slice=args.max_per_slice)
    suite = miner.mine(trajs, version=args.version, parent_suite=parent)
    suite_path, manifest_path = suite.save(args.out_dir)
    print(
        json.dumps(
            {
                "suite_path": str(suite_path),
                "manifest_path": str(manifest_path),
                "manifest": suite.manifest.to_dict(),
            },
            indent=2,
            sort_keys=True,
        )
    )
    return 0


def _cmd_gate(args: argparse.Namespace) -> int:
    trajs = load_trajectories_jsonl(args.logs)
    suite = EvalSuite.load(args.suite, args.manifest) if args.suite else None
    cfg = GateConfig(
        estimator=args.estimator,
        model_kind=args.model_kind,
        alpha=args.alpha,
        min_improvement_lcb=args.min_improvement_lcb,
        min_ess=args.min_ess,
        min_ess_ratio=args.min_ess_ratio,
        max_overlap_violation=args.max_overlap_violation,
        slice_regression_tolerance=args.slice_regression_tolerance,
        check_support=not args.no_support_check,
        check_failure_slices=suite is not None,
    )
    gate = ReleaseGate(cfg)
    decision = gate.evaluate(logged_trajectories=trajs, candidate_policy=None, failure_suite=suite)
    print(decision.to_json())
    return 0 if decision.decision == "PROMOTE" else 1


def _cmd_run_benchmark(args: argparse.Namespace) -> int:
    repo_root = Path(__file__).resolve().parents[2]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from benchmarks.run_all import run_benchmarks

    summary = run_benchmarks(suite=args.suite, out_dir=Path(args.out_dir), quick=args.quick)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="policyloop",
        description="Closed-Loop Off-Policy Evaluation and Failure-Mined Release Gating",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Run an OPE estimator on logged JSONL trajectories")
    p_eval.add_argument("--logs", required=True, help="Path to JSONL trajectory logs")
    p_eval.add_argument(
        "--estimator",
        default="dr",
        choices=["dm", "ips", "snips", "cips", "dr", "trajectory_ips", "pdis", "wpdis"],
    )
    p_eval.add_argument("--model-kind", default="ridge", choices=["ridge", "gbr", "mlp"])
    p_eval.add_argument("--clip-max", type=float, default=None, help="Weight cap for cIPS (default 10.0) or optional cDR")
    p_eval.add_argument("--alpha", type=float, default=0.05)
    p_eval.add_argument("--ci-method", default="asymptotic", choices=["asymptotic", "percentile", "bca"])
    p_eval.set_defaults(func=_cmd_evaluate)

    p_mine = sub.add_parser("mine-failures", help="Mine failures into a versioned evaluation suite")
    p_mine.add_argument("--logs", required=True, help="Path to JSONL trajectory logs")
    p_mine.add_argument("--out-dir", required=True, help="Output directory for suite_vN.jsonl and manifest")
    p_mine.add_argument("--version", type=int, default=1)
    p_mine.add_argument("--reward-threshold", type=float, default=0.5)
    p_mine.add_argument("--max-per-slice", type=int, default=500)
    p_mine.add_argument("--parent-suite", default=None)
    p_mine.add_argument("--parent-manifest", default=None)
    p_mine.set_defaults(func=_cmd_mine_failures)

    p_gate = sub.add_parser("gate", help="Run statistical ReleaseGate on logged trajectories + failure suite")
    p_gate.add_argument("--logs", required=True, help="Path to JSONL trajectories with candidate probs")
    p_gate.add_argument("--suite", default=None, help="Optional path to versioned failure suite JSONL")
    p_gate.add_argument("--manifest", default=None, help="Optional path to suite manifest JSON")
    p_gate.add_argument("--estimator", default="dr", choices=["dm", "ips", "snips", "cips", "dr"])
    p_gate.add_argument("--model-kind", default="ridge", choices=["ridge", "gbr", "mlp"])
    p_gate.add_argument("--alpha", type=float, default=0.05)
    p_gate.add_argument("--min-improvement-lcb", type=float, default=0.0)
    p_gate.add_argument("--min-ess", type=float, default=50.0)
    p_gate.add_argument("--min-ess-ratio", type=float, default=0.05)
    p_gate.add_argument("--max-overlap-violation", type=float, default=0.05)
    p_gate.add_argument("--slice-regression-tolerance", type=float, default=0.02)
    p_gate.add_argument("--no-support-check", action="store_true")
    p_gate.set_defaults(func=_cmd_gate)

    p_bench = sub.add_parser("run-benchmark", help="Run reproducible PolicyLoop benchmark suites")
    p_bench.add_argument("--suite", default="all", choices=["all", "rag", "agent", "closed_loop"])
    p_bench.add_argument("--out-dir", default="benchmarks/results")
    p_bench.add_argument("--quick", action="store_true", help="Run a fast reduced-seed check")
    p_bench.set_defaults(func=_cmd_run_benchmark)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
