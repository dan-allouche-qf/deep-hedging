"""Sanity tests for the Black-Scholes simulator and the closed-form helpers."""
from __future__ import annotations

import math

import numpy as np
import pytest

from deep_hedging.markets import (
    BlackScholesParams,
    BlackScholesSimulator,
    bs_call_price,
    bs_call_delta,
)


@pytest.fixture
def bs_params() -> BlackScholesParams:
    # Section 5.3.1: s0=100, sigma=0.2.
    return BlackScholesParams(s0=100.0, sigma=0.2, r=0.0, q=0.0)


def test_simulator_martingale(bs_params):
    sim = BlackScholesSimulator(bs_params)
    T = 30.0 / 365.0
    out = sim.simulate(200_000, 30, T, seed=42)
    s_T = out["S"][:, -1]
    rel = abs(s_T.mean() - bs_params.s0) / bs_params.s0
    assert rel < 1e-2


def test_call_price_at_maturity(bs_params):
    """At tau = 0 the price is the intrinsic value."""
    S = np.array([90.0, 100.0, 110.0])
    K = 100.0
    p = bs_call_price(S, K, 0.0, bs_params.sigma)
    np.testing.assert_allclose(p, np.maximum(S - K, 0.0))


def test_put_call_parity(bs_params):
    """C - P = S - K e^{-rT}."""
    S = 105.0
    K = 100.0
    T = 0.5
    call = bs_call_price(S, K, T, bs_params.sigma, r=0.05)
    # Put = call - S + K e^{-rT}
    put = call - S + K * math.exp(-0.05 * T)
    # Put price from BS formula:
    from scipy.stats import norm

    d1 = (math.log(S / K) + (0.05 + 0.5 * bs_params.sigma**2) * T) / (bs_params.sigma * math.sqrt(T))
    d2 = d1 - bs_params.sigma * math.sqrt(T)
    put_direct = K * math.exp(-0.05 * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    assert put == pytest.approx(put_direct, rel=1e-10)


def test_delta_bounds(bs_params):
    """Delta in [0, 1] for non-degenerate inputs."""
    S = np.linspace(50.0, 150.0, 11)
    d = bs_call_delta(S, 100.0, 0.1, bs_params.sigma)
    assert d.min() >= 0.0 - 1e-12
    assert d.max() <= 1.0 + 1e-12


def test_delta_atm_close_to_half(bs_params):
    """Deep ITM delta -> 1, deep OTM -> 0, ATM near 0.5."""
    d = bs_call_delta(np.array([1e-2, 100.0, 1e4]), 100.0, 0.25, bs_params.sigma)
    assert d[0] == pytest.approx(0.0, abs=1e-3)
    assert 0.4 < d[1] < 0.6
    assert d[2] == pytest.approx(1.0, abs=1e-3)
