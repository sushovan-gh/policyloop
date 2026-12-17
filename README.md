# PolicyLoop

[![CI](https://github.com/sushovan-gh/policyloop/actions/workflows/ci.yml/badge.svg)](https://github.com/sushovan-gh/policyloop/actions/workflows/ci.yml)

**Closed-Loop Off-Policy Evaluation (OPE) and Failure-Mined Release Gating for Agentic and RAG Systems**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

`policyloop` is a lightweight, reproducible Python framework for evaluating candidate prompts, retrieval strategies, and model-routing policies **offline from logged production trajectories** before live deployment, while automatically mining production failures into versioned regression suites that gate every release.

## Why PolicyLoop?

Deploying prompt, retriever, or tool-routing changes to production RAG and agentic systems via live A/B testing is slow, expensive, and exposes users to avoidable regressions. Conversely, naive offline evaluation (comparing raw mean proxy scores) suffers from covariate shift, selection bias, and blind spots on rare edge-case slices.

PolicyLoop closes the loop in four deterministic stages:
1. **Off-Policy Evaluation (OPE) Engine**: Computes Direct Method (DM), Inverse Propensity Scoring (IPS), Self-Normalized IPS (SNIPS), Clipped IPS (cIPS), K-fold Cross-Fitted Doubly Robust (DR), and multi-step Trajectory IPS / PDIS / WPDIS / Step-DR (with cross-fitted backward Fitted Q-Evaluation).
2. **Uncertainty & Support Diagnostics**: Provides paired and unpaired nonparametric bootstrap (percentile and BCa) and asymptotic/delta-method confidence intervals, Kish's Effective Sample Size (ESS), overlap violation rates, and Generalized Pareto tail-index (k-hat) warnings.
3. **Closed-Loop Failure Miner**: Extracts low-reward, tagged, and cost-inefficient trajectories into deduplicated, SHA-256-verified versioned evaluation suites (`suite_vN.jsonl` + `manifest_vN.json`) with parent-version provenance.
4. **Statistical Release Gate (`ReleaseGate`)**: Emits machine-readable audit decisions (`PROMOTE`, `HOLD_LOW_SUPPORT`, `REJECT_REGRESSION`, `REJECT_NO_GAIN`) requiring positive statistical improvement, valid propensity overlap/ESS, and non-regression across every mined failure slice (evaluated on unconditioned context slices to prevent post-outcome selection bias).

## Installation

```bash
git clone https://github.com/sushovan-gh/policyloop.git
cd policyloop
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## Quickstart

### Python API

```python
from policyloop import (
    FailureMiner,
    GateConfig,
    ReleaseGate,
    doubly_robust,
    load_trajectories_jsonl,
)

# 1. Load logged trajectories (with logging_prob and candidate_prob / candidate_action_probs)
logs = load_trajectories_jsonl("logs.jsonl")

# 2. Estimate candidate policy value with K-fold cross-fitted Doubly Robust OPE
estimate = doubly_robust(logs, model_kind="ridge", n_splits=5, ci_method="bca")
print(f"DR value={estimate.value:.4f} (95% CI: [{estimate.ci_low:.4f}, {estimate.ci_high:.4f}]), ESS={estimate.ess:.1f}")

# 3. Mine failures into a versioned, SHA-256-verified regression suite
miner = FailureMiner(reward_threshold=0.55)
suite_v1 = miner.mine(logs, version=1)
suite_v1.save("eval_suites/")

# 4. Run statistical release gate (overall DR gain + ESS check + mined failure-slice non-regression)
gate = ReleaseGate(GateConfig(estimator="dr", min_ess=100.0, slice_regression_tolerance=0.02))
decision = gate.evaluate(logged_trajectories=logs, failure_suite=suite_v1)
print(decision.to_json())
```

### CLI

```bash
# Off-policy evaluation on JSONL trajectory logs
policyloop evaluate --logs logs.jsonl --estimator dr --ci-method bca

# Mine production failures into a versioned evaluation suite
policyloop mine-failures --logs logs.jsonl --out-dir suites/ --version 1 --reward-threshold 0.55

# Gate a candidate release against logs + mined failure suite
policyloop gate --logs logs.jsonl --suite suites/suite_v1.jsonl --manifest suites/manifest_v1.json

# Reproduce all local benchmarks and paper figures (zero external API keys required)
policyloop run-benchmark --suite all --out-dir benchmarks/results
```

## Verified Local Benchmark Results

All benchmarks run locally on CPU with deterministic seeds and zero external API calls (`python -m benchmarks.run_all --suite all`). Full raw outputs live in `benchmarks/results/` and `benchmarks/SUMMARY.md`.

### 1. Contextual RAG Policy OPE (`rag_ope_benchmark.py`)
Multi-domain 9-action RAG routing (3 retrievers x 3 prompt styles, nonlinear reward interactions, ground-truth V(pi_e) = 0.7469, 30 trials per cell):

| Regime | N | Estimator | Bias | RMSE | 95% CI Coverage | Mean CI Width | Mean ESS |
|---|---:|---|---:|---:|---:|---:|---:|
| Moderate overlap (eps_0=0.22) | 2,500 | DM (Ridge) | -0.0005 | 0.0044 | 40.0% | 0.0038 | 1,009.1 |
| Moderate overlap (eps_0=0.22) | 2,500 | IPS | -0.0017 | 0.0258 | 93.3% | 0.0859 | 1,009.1 |
| Moderate overlap (eps_0=0.22) | 2,500 | SNIPS | -0.0012 | 0.0062 | 96.7% | 0.0231 | 1,009.1 |
| Moderate overlap (eps_0=0.22) | 2,500 | **Cross-Fitted DR** | **-0.0002** | **0.0042** | **96.7%** | **0.0185** | 1,009.1 |
| Low overlap (eps_0=0.06) | 10,000 | DM (Ridge) | -0.0020 | 0.0072 | 3.3% | 0.0019 | 568.5 |
| Low overlap (eps_0=0.06) | 10,000 | IPS | -0.0044 | 0.0257 | 100.0% | 0.1357 | 568.5 |
| Low overlap (eps_0=0.06) | 10,000 | cIPS (M=10) | -0.2860 | 0.2863 | 0.0% | 0.0536 | 568.5 |
| Low overlap (eps_0=0.06) | 10,000 | SNIPS | -0.0031 | 0.0082 | 96.7% | 0.0303 | 568.5 |
| Low overlap (eps_0=0.06) | 10,000 | **Cross-Fitted DR** | **-0.0021** | **0.0073** | **96.7%** | **0.0252** | 568.5 |

### 2. Multi-Step Tool-Use Agent Trajectory OPE (`agent_multistep_benchmark.py`)
Sequential search -> verify -> synthesize trajectories (N=1,000 trajectories/trial, 25 trials/cell, gamma=0.95):

| Regime | Horizon H | Trajectory IPS RMSE | PDIS RMSE | WPDIS RMSE | **Step-DR RMSE** | Step-DR 95% Cov. |
|---|---:|---:|---:|---:|---:|---:|
| Moderate shift | 3 | 0.0304 | 0.0284 | 0.0153 | **0.0096** | 96.0% |
| Moderate shift | 5 | 0.0619 | 0.0509 | 0.0173 | **0.0118** | 96.0% |
| High shift | 3 | 0.0559 | 0.0496 | 0.0126 | **0.0091** | 100.0% |
| High shift | 5 | 0.1676 | 0.1222 | 0.0365 | **0.0213** | 96.0% |

At horizon H=5 under high policy shift, Cross-Fitted Step-DR reduces RMSE by **7.9x** over Trajectory IPS and **5.7x** over PDIS while maintaining 96.0% empirical CI coverage.

### 3. Closed-Loop Failure Mining & Release Gating (`closed_loop_benchmark.py`)
8-round deployment simulation (1,000 queries/round, 20 seeds) mixing balanced improvements, slice-regressing shortcuts, noisy candidates, and low-support shifts:

| Gating Strategy | Final Overall Reward | Final Worst-Slice Reward | False Promotion Rate | Slice Regressions / Seed |
|---|---:|---:|---:|---:|
| Naive Mean Deploy | 0.7762 | 0.6167 | 18.4% | 0.95 |
| IPS-Only Gate | 0.7493 | 0.6124 | 4.3% | 0.20 |
| DR-Only Gate | 0.7720 | 0.5599 | 12.6% | 0.65 |
| **PolicyLoop (DR + ESS + Slice Gate)** | **0.7521** | **0.6081** | **6.2%** | **0.30** |

Compared to DR-Only gating, PolicyLoop cuts false promotions by **51%** (`12.6% -> 6.2%`), reduces slice-regressing deployments by **54%** (`0.65 -> 0.30`), and improves final worst-slice reward by **+0.0482** (`0.5599 -> 0.6081`).

## Repository Structure

```
policyloop/
├── src/policyloop/        # Core Python package (schema, reward_model, estimators, uncertainty, failure_miner, gate, closed_loop, cli)
├── tests/                 # Pytest unit & integration test suite
├── benchmarks/            # Deterministic local benchmarks, plotting scripts, and raw JSON/CSV results
└── paper/                 # arXiv-ready LaTeX paper (main.tex, references.bib, main.pdf, figures/)
```

## Paper & Citation

An accompanying technical paper draft is included in `paper/main.tex` (compiled to `paper/main.pdf`).

```bibtex
@misc{mandal2026policyloop,
  title={PolicyLoop: Closed-Loop Off-Policy Evaluation and Failure-Mined Release Gating for Agentic and RAG Systems},
  author={Mandal, Sushovan},
  year={2026},
  note={Independent Research, open-source software at https://github.com/sushovan-gh/policyloop}
}
```

## License

MIT License — see [LICENSE](LICENSE).
