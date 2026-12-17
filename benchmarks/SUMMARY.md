# PolicyLoop Reproducible Benchmark Summary
## Benchmark 1: Contextual RAG Policy OPE
- Ground-truth candidate value V(pi_e): **0.7469** (logging moderate: 0.6159, low-overlap: 0.5495)
- Trials per (regime, N) cell: **30**

| Regime | N | Estimator | Bias | RMSE | 95% CI Coverage | Mean CI Width | Mean ESS |
|---|---:|---|---:|---:|---:|---:|---:|
| moderate_overlap | 500 | DM | +0.0032 | 0.0094 | 40.0% | 0.0106 | 202.2 |
| moderate_overlap | 500 | IPS | +0.0048 | 0.0489 | 93.3% | 0.1939 | 202.2 |
| moderate_overlap | 500 | SNIPS | +0.0032 | 0.0122 | 96.7% | 0.0515 | 202.2 |
| moderate_overlap | 500 | CIPS | +0.0048 | 0.0489 | 93.3% | 0.1939 | 202.2 |
| moderate_overlap | 500 | DR | +0.0037 | 0.0114 | 93.3% | 0.0451 | 202.2 |
| moderate_overlap | 2500 | DM | -0.0005 | 0.0044 | 40.0% | 0.0038 | 1009.1 |
| moderate_overlap | 2500 | IPS | -0.0017 | 0.0258 | 93.3% | 0.0859 | 1009.1 |
| moderate_overlap | 2500 | SNIPS | -0.0012 | 0.0062 | 96.7% | 0.0231 | 1009.1 |
| moderate_overlap | 2500 | CIPS | -0.0017 | 0.0258 | 93.3% | 0.0859 | 1009.1 |
| moderate_overlap | 2500 | DR | -0.0002 | 0.0042 | 96.7% | 0.0185 | 1009.1 |
| moderate_overlap | 10000 | DM | +0.0000 | 0.0022 | 23.3% | 0.0018 | 4026.8 |
| moderate_overlap | 10000 | IPS | +0.0028 | 0.0101 | 93.3% | 0.0432 | 4026.8 |
| moderate_overlap | 10000 | SNIPS | +0.0008 | 0.0029 | 100.0% | 0.0116 | 4026.8 |
| moderate_overlap | 10000 | CIPS | +0.0028 | 0.0101 | 93.3% | 0.0432 | 4026.8 |
| moderate_overlap | 10000 | DR | +0.0001 | 0.0022 | 100.0% | 0.0092 | 4026.8 |
| low_overlap | 500 | DM | -0.0107 | 0.0351 | 16.7% | 0.0123 | 29.6 |
| low_overlap | 500 | IPS | -0.0039 | 0.1896 | 80.0% | 0.5964 | 29.6 |
| low_overlap | 500 | SNIPS | -0.0085 | 0.0370 | 90.0% | 0.1284 | 29.6 |
| low_overlap | 500 | CIPS | -0.2867 | 0.2953 | 6.7% | 0.2359 | 29.6 |
| low_overlap | 500 | DR | -0.0107 | 0.0349 | 83.3% | 0.1378 | 29.6 |
| low_overlap | 2500 | DM | -0.0005 | 0.0127 | 23.3% | 0.0051 | 144.3 |
| low_overlap | 2500 | IPS | -0.0349 | 0.0772 | 86.7% | 0.2596 | 144.3 |
| low_overlap | 2500 | SNIPS | -0.0065 | 0.0190 | 90.0% | 0.0603 | 144.3 |
| low_overlap | 2500 | CIPS | -0.2945 | 0.2959 | 0.0% | 0.1059 | 144.3 |
| low_overlap | 2500 | DR | -0.0004 | 0.0140 | 86.7% | 0.0518 | 144.3 |
| low_overlap | 10000 | DM | -0.0020 | 0.0072 | 3.3% | 0.0019 | 568.5 |
| low_overlap | 10000 | IPS | -0.0044 | 0.0257 | 100.0% | 0.1357 | 568.5 |
| low_overlap | 10000 | SNIPS | -0.0031 | 0.0082 | 96.7% | 0.0303 | 568.5 |
| low_overlap | 10000 | CIPS | -0.2860 | 0.2863 | 0.0% | 0.0536 | 568.5 |
| low_overlap | 10000 | DR | -0.0021 | 0.0073 | 96.7% | 0.0252 | 568.5 |

## Benchmark 2: Multi-Step Tool-Use Agent Trajectory OPE
- Trajectories per trial: **1000**, trials per cell: **25**

| Regime | Horizon | Estimator | True V(pi_e) | Bias | RMSE | 95% CI Coverage | Mean ESS |
|---|---:|---|---:|---:|---:|---:|---:|
| moderate_shift | 3 | trajectory_ips | 0.6995 | -0.0017 | 0.0304 | 84.0% | 647.8 |
| moderate_shift | 3 | pdis | 0.6995 | -0.0012 | 0.0284 | 84.0% | 647.8 |
| moderate_shift | 3 | wpdis | 0.6995 | -0.0012 | 0.0153 | 92.0% | 647.8 |
| moderate_shift | 3 | step_dr | 0.6995 | -0.0019 | 0.0096 | 96.0% | 647.8 |
| moderate_shift | 4 | trajectory_ips | 0.9556 | -0.0041 | 0.0391 | 88.0% | 532.8 |
| moderate_shift | 4 | pdis | 0.9556 | -0.0035 | 0.0333 | 96.0% | 532.8 |
| moderate_shift | 4 | wpdis | 0.9556 | -0.0008 | 0.0160 | 100.0% | 532.8 |
| moderate_shift | 4 | step_dr | 0.9556 | +0.0021 | 0.0113 | 92.0% | 532.8 |
| moderate_shift | 5 | trajectory_ips | 1.2404 | +0.0126 | 0.0619 | 88.0% | 428.9 |
| moderate_shift | 5 | pdis | 1.2404 | +0.0137 | 0.0509 | 92.0% | 428.9 |
| moderate_shift | 5 | wpdis | 1.2404 | +0.0038 | 0.0173 | 96.0% | 428.9 |
| moderate_shift | 5 | step_dr | 1.2404 | +0.0051 | 0.0118 | 96.0% | 428.9 |
| high_shift | 3 | trajectory_ips | 0.7696 | +0.0011 | 0.0559 | 88.0% | 267.2 |
| high_shift | 3 | pdis | 0.7696 | +0.0018 | 0.0496 | 92.0% | 267.2 |
| high_shift | 3 | wpdis | 0.7696 | +0.0006 | 0.0126 | 100.0% | 267.2 |
| high_shift | 3 | step_dr | 0.7696 | +0.0001 | 0.0091 | 100.0% | 267.2 |
| high_shift | 4 | trajectory_ips | 1.0472 | +0.0021 | 0.0854 | 96.0% | 154.2 |
| high_shift | 4 | pdis | 1.0472 | +0.0066 | 0.0691 | 96.0% | 154.2 |
| high_shift | 4 | wpdis | 1.0472 | +0.0006 | 0.0213 | 96.0% | 154.2 |
| high_shift | 4 | step_dr | 1.0472 | -0.0001 | 0.0169 | 88.0% | 154.2 |
| high_shift | 5 | trajectory_ips | 1.3258 | +0.0119 | 0.1676 | 92.0% | 90.5 |
| high_shift | 5 | pdis | 1.3258 | +0.0138 | 0.1222 | 88.0% | 90.5 |
| high_shift | 5 | wpdis | 1.3258 | -0.0059 | 0.0365 | 92.0% | 90.5 |
| high_shift | 5 | step_dr | 1.3258 | -0.0014 | 0.0213 | 96.0% | 90.5 |

## Benchmark 3: Closed-Loop Failure Mining & Release Gating
- Rounds: **8**, queries/round: **1000**, seeds: **20**

| Strategy | Final Overall Reward | Cumulative Reward (8 Rds) | Final Worst-Slice Reward | False Promotion Rate | True Promotion Rate | Slice Regressions / Seed |
|---|---:|---:|---:|---:|---:|---:|
| naive_mean | 0.7762 | 5.7079 | 0.6167 | 18.4% | 98.2% | 0.95 |
| ips_only | 0.7493 | 5.6163 | 0.6124 | 4.3% | 89.4% | 0.20 |
| dr_only | 0.7720 | 5.6908 | 0.5599 | 12.6% | 89.5% | 0.65 |
| policyloop | 0.7521 | 5.6256 | 0.6081 | 6.2% | 87.5% | 0.30 |

