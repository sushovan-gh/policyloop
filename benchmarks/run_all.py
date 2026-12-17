"""Master runner for all PolicyLoop benchmarks, markdown summary, and publication figures."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

from benchmarks.agent_multistep_benchmark import run_agent_multistep_benchmark
from benchmarks.closed_loop_benchmark import run_closed_loop_benchmark
from benchmarks.plot_figures import generate_all_figures
from benchmarks.rag_ope_benchmark import run_rag_ope_benchmark


def _write_summary_markdown(results_dir: Path, summary_path: Path) -> None:
    lines: list[str] = ["# PolicyLoop Reproducible Benchmark Summary\n"]

    rag_file = results_dir / "rag_ope_results.json"
    if rag_file.exists():
        rag = json.loads(rag_file.read_text(encoding="utf-8"))
        lines.append("## Benchmark 1: Contextual RAG Policy OPE\n")
        lines.append(
            f"- Ground-truth candidate value V(pi_e): **{rag['true_v_candidate']:.4f}** "
            f"(logging moderate: {rag['true_v_logging_moderate']:.4f}, low-overlap: {rag['true_v_logging_low']:.4f})\n"
        )
        lines.append(f"- Trials per (regime, N) cell: **{rag['n_trials']}**\n\n")
        lines.append("| Regime | N | Estimator | Bias | RMSE | 95% CI Coverage | Mean CI Width | Mean ESS |\n")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|\n")
        for r in rag["rows"]:
            if r["n"] in (500, 2500, 10000):
                lines.append(
                    f"| {r['regime']} | {r['n']} | {r['estimator'].upper()} | "
                    f"{r['bias']:+.4f} | {r['rmse']:.4f} | {r['ci_coverage_95']*100:.1f}% | "
                    f"{r['mean_ci_width']:.4f} | {r['mean_ess']:.1f} |\n"
                )
        lines.append("\n")

    ag_file = results_dir / "agent_multistep_results.json"
    if ag_file.exists():
        ag = json.loads(ag_file.read_text(encoding="utf-8"))
        lines.append("## Benchmark 2: Multi-Step Tool-Use Agent Trajectory OPE\n")
        lines.append(f"- Trajectories per trial: **{ag['n_trajectories']}**, trials per cell: **{ag['n_trials']}**\n\n")
        lines.append("| Regime | Horizon | Estimator | True V(pi_e) | Bias | RMSE | 95% CI Coverage | Mean ESS |\n")
        lines.append("|---|---:|---|---:|---:|---:|---:|---:|\n")
        for r in ag["rows"]:
            lines.append(
                f"| {r['regime']} | {r['horizon']} | {r['estimator']} | {r['true_v_candidate']:.4f} | "
                f"{r['bias']:+.4f} | {r['rmse']:.4f} | {r['ci_coverage_95']*100:.1f}% | {r['mean_ess']:.1f} |\n"
            )
        lines.append("\n")

    cl_file = results_dir / "closed_loop_results.json"
    if cl_file.exists():
        cl = json.loads(cl_file.read_text(encoding="utf-8"))
        lines.append("## Benchmark 3: Closed-Loop Failure Mining & Release Gating\n")
        lines.append(f"- Rounds: **{cl['n_rounds']}**, queries/round: **{cl['n_per_round']}**, seeds: **{cl['n_seeds']}**\n\n")
        lines.append(
            "| Strategy | Final Overall Reward | Cumulative Reward (8 Rds) | Final Worst-Slice Reward | "
            "False Promotion Rate | True Promotion Rate | Slice Regressions / Seed |\n"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|\n")
        for s in cl["summary"]:
            lines.append(
                f"| {s['strategy']} | {s['final_overall_reward']:.4f} | {s['cumulative_overall_reward']:.4f} | "
                f"{s['final_worst_slice_reward']:.4f} | {s['false_promotion_rate']*100:.1f}% | "
                f"{s['true_promotion_rate']*100:.1f}% | {s['slice_regression_deploys_per_seed']:.2f} |\n"
            )
        lines.append("\n")

    summary_path.write_text("".join(lines), encoding="utf-8")


def run_benchmarks(suite: str = "all", out_dir: Path = Path("benchmarks/results"), quick: bool = False) -> dict[str, Any]:
    t0 = time.perf_counter()
    ran: dict[str, Any] = {}
    if suite in ("all", "rag"):
        ran["rag"] = run_rag_ope_benchmark(
            out_dir,
            sample_sizes=[250, 500, 1000] if quick else [250, 500, 1000, 2500, 5000, 10000],
            n_trials=5 if quick else 30,
        )["true_v_candidate"]
    if suite in ("all", "agent"):
        ran["agent"] = len(
            run_agent_multistep_benchmark(
                out_dir,
                horizons=[3, 4, 5],
                n_trajectories=400 if quick else 1000,
                n_trials=5 if quick else 25,
            )["rows"]
        )
    if suite in ("all", "closed_loop"):
        ran["closed_loop"] = run_closed_loop_benchmark(
            out_dir,
            n_rounds=8,
            n_per_round=600 if quick else 1000,
            n_seeds=4 if quick else 20,
        )["summary"]

    repo_root = Path(__file__).resolve().parents[1]
    _write_summary_markdown(out_dir, repo_root / "benchmarks" / "SUMMARY.md")
    figs = generate_all_figures(out_dir, repo_root / "paper" / "figures")
    elapsed = round(time.perf_counter() - t0, 2)
    return {"suite": suite, "elapsed_sec": elapsed, "figures": figs, "ran": ran}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PolicyLoop benchmarks and generate figures")
    parser.add_argument("--suite", default="all", choices=["all", "rag", "agent", "closed_loop"])
    parser.add_argument("--out-dir", default="benchmarks/results")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    out = run_benchmarks(suite=args.suite, out_dir=Path(args.out_dir), quick=args.quick)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
