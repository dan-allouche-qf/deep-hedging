"""Heston Fourier pricing tests.

We compare the Lewis-formula Heston price to a Monte-Carlo estimate from the
Heston simulator on a single ATM call, and check that the BS sub-case is
recovered when vol-of-vol is set to zero (so V_t is deterministic).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from deep_hedging.benchmarks import HestonFourierParams, heston_call_price
from deep_hedging.markets import (
    HestonParams,
    HestonSimulator,
    BlackScholesParams,
    BlackScholesSimulator,
    bs_call_price,
)


def test_heston_recovers_bs_in_zero_volvol_limit():
    """With sigma -> 0 and v0 = b, V_t is deterministic equal to b.

    The Heston price should then match BS with sigma_BS = sqrt(b).
    """
    s0 = 100.0
    K = 100.0
    T = 30.0 / 365.0
    b = 0.04
    params = HestonFourierParams(alpha=1.0, b=b, sigma=1e-6, rho=0.0)
    h_price = float(heston_call_price(np.array([s0]), np.array([b]), K, T, params).item())
    bs = bs_call_price(s0, K, T, math.sqrt(b))
    assert abs(h_price - bs) < 1e-3, (h_price, bs)


def test_heston_call_matches_simulator_mc():
    """Match Lewis price to MC under the article's parameters within MC noise."""
    p = HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
    fp = HestonFourierParams(alpha=p.alpha, b=p.b, sigma=p.sigma, rho=p.rho)
    K = 100.0
    T = 30.0 / 365.0
    # Fourier price at t = 0:
    price_fourier = float(
        heston_call_price(np.array([p.s0]), np.array([p.v0]), K, T, fp).item()
    )
    # MC price (large sample):
    sim = HestonSimulator(p)
    out = sim.simulate(500_000, 30, T, seed=42)
    s_T = out["S"][:, -1]
    payoff = np.maximum(s_T - K, 0.0)
    mc = float(payoff.mean())
    # ~1.6-1.7 per the paper (q = 1.69).
    se = float(payoff.std() / math.sqrt(payoff.size))
    diff = abs(price_fourier - mc)
    assert diff < 4.0 * se, (price_fourier, mc, se)
    # Sanity: price should be close to the paper's value of q = 1.69.
    assert 1.5 < price_fourier < 1.9, price_fourier


def test_heston_call_payoff_at_maturity():
    """At tau = 0 the Fourier formula collapses to (S - K)^+."""
    params = HestonFourierParams(alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
    S = np.array([95.0, 100.0, 105.0])
    V = np.array([0.04, 0.04, 0.04])
    p = heston_call_price(S, V, 100.0, 0.0, params)
    np.testing.assert_allclose(p, np.maximum(S - 100.0, 0.0))
