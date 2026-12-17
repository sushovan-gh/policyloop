"""Generate publication-quality matplotlib figures (.pdf and .png) from benchmark JSON outputs."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
    }
)

EST_STYLES = {
    "dm": ("DM (Ridge)", "#7f7f7f", "--", "s"),
    "ips": ("IPS", "#d62728", ":", "^"),
    "snips": ("SNIPS", "#ff7f0e", "-.", "v"),
    "cips": ("cIPS (M=10)", "#9467bd", "--", "D"),
    "dr": ("Cross-Fitted DR", "#1f77b4", "-", "o"),
}

MS_STYLES = {
    "trajectory_ips": ("Trajectory IPS", "#d62728", ":", "^"),
    "pdis": ("PDIS", "#ff7f0e", "-.", "v"),
    "wpdis": ("WPDIS", "#2ca02c", "--", "s"),
    "step_dr": ("Step-DR (Cross-Fitted FQE)", "#1f77b4", "-", "o"),
}

STRAT_STYLES = {
    "naive_mean": ("Naive Mean Deploy", "#7f7f7f", "--", "s"),
    "ips_only": ("IPS-Only Gate", "#d62728", ":", "^"),
    "dr_only": ("DR-Only Gate", "#ff7f0e", "-.", "D"),
    "policyloop": ("PolicyLoop (DR + ESS + Slice Gate)", "#1f77b4", "-", "o"),
}


def plot_fig1_ope_scaling(results_dir: Path, figures_dir: Path) -> None:
    data = json.loads((results_dir / "rag_ope_results.json").read_text(encoding="utf-8"))
    rows = data["rows"]

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.8), sharex=True)
    regimes = [
        ("moderate_overlap", "Moderate Overlap ($\\epsilon_0=0.22, \\tau_0=1.1$)"),
        ("low_overlap", "Low Overlap ($\\epsilon_0=0.06, \\tau_0=0.75$)"),
    ]

    for col, (reg, title) in enumerate(regimes):
        ax_rmse = axes[0, col]
        ax_cov = axes[1, col]
        for est, (label, color, ls, marker) in EST_STYLES.items():
            sub = sorted([r for r in rows if r["regime"] == reg and r["estimator"] == est], key=lambda x: x["n"])
            ns = [r["n"] for r in sub]
            rmses = [r["rmse"] for r in sub]
            covs = [r["ci_coverage_95"] * 100.0 for r in sub]
            ax_rmse.plot(ns, rmses, label=label, color=color, linestyle=ls, marker=marker, linewidth=1.8, markersize=5)
            ax_cov.plot(ns, covs, label=label, color=color, linestyle=ls, marker=marker, linewidth=1.8, markersize=5)

        ax_rmse.set_xscale("log")
        ax_rmse.set_yscale("log")
        ax_rmse.set_title(title)
        ax_rmse.grid(True, which="both", linestyle=":", alpha=0.45)
        if col == 0:
            ax_rmse.set_ylabel("Empirical RMSE (log scale)")
            ax_cov.set_ylabel("95% CI Coverage (%)")

        ax_cov.axhline(95.0, color="#222222", linestyle="--", linewidth=1.0, alpha=0.7, label="Nominal 95%")
        ax_cov.set_ylim(0, 105)
        ax_cov.set_xlabel("Logged Sample Size $N$ (log scale)")
        ax_cov.grid(True, which="both", linestyle=":", alpha=0.45)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    for ext in ("pdf", "png"):
        fig.savefig(figures_dir / f"fig1_ope_scaling.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig2_multistep_horizon(results_dir: Path, figures_dir: Path) -> None:
    data = json.loads((results_dir / "agent_multistep_results.json").read_text(encoding="utf-8"))
    rows = data["rows"]

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), sharey=False)
    regimes = [("moderate_shift", "Moderate Policy Shift"), ("high_shift", "High Policy Shift")]

    for col, (reg, title) in enumerate(regimes):
        ax = axes[col]
        for est, (label, color, ls, marker) in MS_STYLES.items():
            sub = sorted([r for r in rows if r["regime"] == reg and r["estimator"] == est], key=lambda x: x["horizon"])
            hs = [r["horizon"] for r in sub]
            rmses = [r["rmse"] for r in sub]
            ax.plot(hs, rmses, label=label, color=color, linestyle=ls, marker=marker, linewidth=2.0, markersize=6)
        ax.set_xticks([3, 4, 5])
        ax.set_xlabel("Agent Trajectory Horizon $H$ (steps)")
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.5)
        if col == 0:
            ax.set_ylabel("Empirical RMSE")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    for ext in ("pdf", "png"):
        fig.savefig(figures_dir / f"fig2_multistep_horizon.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_fig3_closed_loop_rounds(results_dir: Path, figures_dir: Path) -> None:
    data = json.loads((results_dir / "closed_loop_results.json").read_text(encoding="utf-8"))
    per_round = data["per_round"]
    summary = data["summary"]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.8))
    ax_ov, ax_ws, ax_bad = axes

    for strat, (label, color, ls, marker) in STRAT_STYLES.items():
        sub = sorted([r for r in per_round if r["strategy"] == strat], key=lambda x: x["round"])
        rounds = [r["round"] for r in sub]
        ov = [r["mean_overall_reward"] for r in sub]
        ws = [r["mean_worst_slice_reward"] for r in sub]
        ax_ov.plot(rounds, ov, label=label, color=color, linestyle=ls, marker=marker, linewidth=1.9, markersize=5)
        ax_ws.plot(rounds, ws, label=label, color=color, linestyle=ls, marker=marker, linewidth=1.9, markersize=5)

    ax_ov.set_title("True Deployed Overall Reward")
    ax_ov.set_xlabel("Deployment Round")
    ax_ov.set_ylabel("Expected Reward")
    ax_ov.grid(True, linestyle=":", alpha=0.5)

    ax_ws.set_title("Worst Failure-Slice Reward")
    ax_ws.set_xlabel("Deployment Round")
    ax_ws.set_ylabel("Worst-Slice Expected Reward")
    ax_ws.grid(True, linestyle=":", alpha=0.5)

    strat_order = ["naive_mean", "ips_only", "dr_only", "policyloop"]
    short_labels = ["Naive", "IPS-Only", "DR-Only", "PolicyLoop"]
    fpr = [next(s["false_promotion_rate"] * 100.0 for s in summary if s["strategy"] == st) for st in strat_order]
    colors = [STRAT_STYLES[st][1] for st in strat_order]
    bars = ax_bad.bar(short_labels, fpr, color=colors, width=0.58, alpha=0.9)
    for bar, val in zip(bars, fpr):
        ax_bad.text(bar.get_x() + bar.get_width() / 2.0, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8.5)
    ax_bad.set_title("False Promotion Rate (Bad/Regressing)")
    ax_bad.set_ylabel("False Promotions (%)")
    ax_bad.set_ylim(0, max(max(fpr) * 1.22, 15.0))
    ax_bad.grid(True, axis="y", linestyle=":", alpha=0.5)

    handles, labels = ax_ov.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    for ext in ("pdf", "png"):
        fig.savefig(figures_dir / f"fig3_closed_loop_rounds.{ext}", bbox_inches="tight")
    plt.close(fig)


def generate_all_figures(results_dir: Path, figures_dir: Path) -> list[str]:
    figures_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    if (results_dir / "rag_ope_results.json").exists():
        plot_fig1_ope_scaling(results_dir, figures_dir)
        generated.extend(["fig1_ope_scaling.pdf", "fig1_ope_scaling.png"])
    if (results_dir / "agent_multistep_results.json").exists():
        plot_fig2_multistep_horizon(results_dir, figures_dir)
        generated.extend(["fig2_multistep_horizon.pdf", "fig2_multistep_horizon.png"])
    if (results_dir / "closed_loop_results.json").exists():
        plot_fig3_closed_loop_rounds(results_dir, figures_dir)
        generated.extend(["fig3_closed_loop_rounds.pdf", "fig3_closed_loop_rounds.png"])
    return generated


if __name__ == "__main__":
    generate_all_figures(Path("benchmarks/results"), Path("paper/figures"))
