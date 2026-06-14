"""Sanity tests for the Heston simulator.

We check that:

1. The conditional first two moments of the CIR variance increment match the
   closed-form formulas (Cox, Ingersoll & Ross 1985, Glasserman 2004 §3.4).
2. The simulated spot is approximately a martingale under zero rate (within
   Monte-Carlo noise).
3. The variance-swap closed-form ``L(t, V_t)`` reduces to ``b(T-t)`` when
   ``V_t = b`` (the stationary mean).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from deep_hedging.markets import (
    HestonParams,
    HestonSimulator,
    variance_swap_residual,
)


@pytest.fixture
def article_params() -> HestonParams:
    return HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)


def test_feller_violated(article_params):
    """2 alpha b = 0.08 vs sigma^2 = 4 -> Feller is violated by a wide margin."""
    assert article_params.feller_lhs == pytest.approx(0.08, rel=1e-12)
    assert article_params.feller_rhs == pytest.approx(4.0, rel=1e-12)
    assert not article_params.feller_satisfied


def test_cir_first_two_moments(article_params):
    """E[V_T|V_0] and Var[V_T|V_0] match Cox-Ingersoll-Ross closed form."""
    p = article_params
    T = 30.0 / 365.0
    n_paths = 200_000
    n_steps = 30

    sim = HestonSimulator(p)
    out = sim.simulate(n_paths, n_steps, T, seed=42)
    v_T = out["V"][:, -1]

    # Conditional mean / variance (Glasserman §3.4):
    a = math.exp(-p.alpha * T)
    expected_mean = p.b + (p.v0 - p.b) * a
    expected_var = (
        p.v0 * p.sigma**2 / p.alpha * (a - a**2)
        + p.b * p.sigma**2 / (2.0 * p.alpha) * (1.0 - a) ** 2
    )

    mean_err = abs(v_T.mean() - expected_mean) / expected_mean
    var_err = abs(v_T.var() - expected_var) / expected_var

    # Tight tolerance: <1% relative error on the mean, <3% on the variance.
    assert mean_err < 1e-2, (v_T.mean(), expected_mean)
    assert var_err < 3e-2, (v_T.var(), expected_var)


def test_spot_martingale_under_zero_rate(article_params):
    """Without rates or dividends, E[S_T] should be close to S_0."""
    p = article_params
    T = 30.0 / 365.0
    n_paths = 200_000
    n_steps = 30
    sim = HestonSimulator(p)
    out = sim.simulate(n_paths, n_steps, T, seed=11)
    s_T = out["S"][:, -1]
    # 1% tolerance is loose enough to absorb both MC noise and the trapezoidal
    # bias of the conditional log-spot scheme.
    rel = abs(s_T.mean() - p.s0) / p.s0
    assert rel < 1e-2, (s_T.mean(), p.s0, rel)


def test_variance_swap_stationary_residual(article_params):
    """L(t, b) = b * (T - t): stationary variance gives purely linear price."""
    p = article_params
    T = 30.0 / 365.0
    t = np.linspace(0.0, T, 7)
    L = variance_swap_residual(t, np.full_like(t, p.b), T, p.alpha, p.b)
    np.testing.assert_allclose(L, p.b * (T - t), atol=1e-12)


def test_variance_swap_at_maturity(article_params):
    """L(T, v) = 0 for any v."""
    p = article_params
    T = 30.0 / 365.0
    L = variance_swap_residual(np.array([T]), np.array([0.12]), T, p.alpha, p.b)
    np.testing.assert_allclose(L, 0.0, atol=1e-12)


def test_variance_paths_non_negative(article_params):
    p = article_params
    T = 30.0 / 365.0
    sim = HestonSimulator(p)
    out = sim.simulate(5_000, 30, T, seed=7)
    assert (out["V"] >= 0.0).all()


def test_integrated_variance_monotone(article_params):
    p = article_params
    T = 30.0 / 365.0
    sim = HestonSimulator(p)
    out = sim.simulate(2_000, 30, T, seed=3)
    iv = out["IV"]
    diffs = np.diff(iv, axis=1)
    assert (diffs >= -1e-8).all()
