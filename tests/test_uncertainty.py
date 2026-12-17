"""Unit tests for bootstrap/asymptotic CIs and importance-weight diagnostics."""

import numpy as np

from policyloop.uncertainty import (
    asymptotic_ci,
    bootstrap_ci,
    compute_weight_diagnostics,
    paired_improvement_ci,
    snips_asymptotic_ci,
)


def test_weight_diagnostics_exact_ess_and_warnings() -> None:
    uniform_w = np.ones(100)
    diag_u = compute_weight_diagnostics(uniform_w, logging_probs=np.full(100, 0.25))
    assert np.isclose(diag_u.ess, 100.0)
    assert np.isclose(diag_u.ess_ratio, 1.0)
    assert not diag_u.heavy_tail_warning

    spike_w = np.zeros(100)
    spike_w[0] = 100.0
    diag_s = compute_weight_diagnostics(spike_w, logging_probs=np.full(100, 0.005))
    assert np.isclose(diag_s.ess, 1.0)
    assert diag_s.heavy_tail_warning
    assert diag_s.overlap_violation_rate == 1.0


def test_confidence_intervals_and_paired_improvement() -> None:
    rng = np.random.default_rng(11)
    base = rng.normal(0.5, 0.2, size=400)
    cand = base + rng.normal(0.1, 0.05, size=400)

    m_a, se_a, lo_a, hi_a = asymptotic_ci(cand)
    m_p, se_p, lo_p, hi_p = bootstrap_ci(cand, method="percentile", n_bootstrap=500, seed=11)
    m_b, se_b, lo_b, hi_b = bootstrap_ci(cand, method="bca", n_bootstrap=500, seed=11)

    assert np.isclose(m_a, m_p) and np.isclose(m_a, m_b)
    assert lo_a < m_a < hi_a
    assert lo_p < m_p < hi_p
    assert lo_b < m_b < hi_b

    delta, _, d_lo, d_hi = paired_improvement_ci(cand, base, method="bca", n_bootstrap=500, seed=11)
    assert delta > 0.08
    assert d_lo > 0.05
    assert d_hi > d_lo

    w = rng.uniform(0.5, 2.0, size=400)
    s_val, s_se, s_lo, s_hi = snips_asymptotic_ci(w, cand)
    assert s_lo < s_val < s_hi
    assert s_se > 0.0
