"""Sanity tests for the risk-measure modules.

The Rockafellar-Uryasev OCE form for CVaR has a known empirical minimiser at
``w = VaR_alpha(X)``.  We verify that the parametric ``CVaR`` evaluated at
this empirical minimiser matches the empirical sample CVaR within a tight
tolerance.
"""
from __future__ import annotations

import math

import torch

from deep_hedging.risk_measures import (
    CVaR,
    EntropicRisk,
    MeanVariance,
    OCERisk,
    WangTransformRisk,
    SpectralRisk,
)


def _empirical_cvar(X: torch.Tensor, alpha: float) -> float:
    X = X.flatten()
    sorted_X, _ = torch.sort(X)
    k = max(1, int(math.floor((1.0 - alpha) * X.numel())))
    return float(-sorted_X[:k].mean())


def test_cvar_at_optimal_w_matches_empirical():
    torch.manual_seed(0)
    X = torch.randn(20_000)
    alpha = 0.95
    cvar = CVaR(alpha)
    # Set w = VaR_alpha(X) ~ negative alpha-quantile
    sorted_X, _ = torch.sort(X)
    k = max(1, int(math.floor((1.0 - alpha) * X.numel())))
    var_alpha = -sorted_X[k - 1].item()
    with torch.no_grad():
        cvar.w.copy_(torch.tensor(var_alpha))
        value = cvar(X).item()
    emp = _empirical_cvar(X, alpha)
    assert abs(value - emp) < 1e-3, (value, emp)


def test_cvar_optimisation_converges_to_empirical():
    torch.manual_seed(1)
    X = torch.randn(20_000)
    alpha = 0.9
    cvar = CVaR(alpha)
    opt = torch.optim.Adam([cvar.w], lr=0.1)
    for _ in range(500):
        opt.zero_grad()
        loss = cvar(X)
        loss.backward()
        opt.step()
    final = cvar(X).item()
    emp = _empirical_cvar(X, alpha)
    assert abs(final - emp) < 5e-3, (final, emp)


def test_entropic_monotone_in_lambda():
    torch.manual_seed(2)
    X = torch.randn(10_000) - 0.5      # negative-mean (risky)
    vals = []
    for lam in [0.1, 0.5, 1.0, 2.0, 5.0]:
        rho = EntropicRisk(lam)
        vals.append(rho(X).item())
    # Increasing lambda increases risk for a risky position
    for v_prev, v_next in zip(vals[:-1], vals[1:]):
        assert v_next > v_prev - 1e-6, vals


def test_entropic_cash_invariance():
    torch.manual_seed(3)
    X = torch.randn(20_000)
    rho = EntropicRisk(1.5)
    c = 2.0
    # rho(X + c) = rho(X) - c
    base = rho(X).item()
    shifted = rho(X + c).item()
    assert abs((shifted - (base - c))) < 1e-4


def test_mean_variance_zero_at_zero():
    rho = MeanVariance()
    X = torch.zeros(1000)
    assert rho(X).item() == 0.0


def test_oce_equivalent_to_cvar():
    """OCE with ell(x) = max(x, 0) / (1 - alpha) recovers CVaR."""
    torch.manual_seed(4)
    X = torch.randn(20_000)
    alpha = 0.95
    cvar = CVaR(alpha)
    oce = OCERisk(loss=lambda x: torch.relu(x) / (1.0 - alpha))
    # Same initial w; same value
    with torch.no_grad():
        oce.w.copy_(cvar.w)
    assert abs(cvar(X).item() - oce(X).item()) < 1e-6


def test_wang_transform_recovers_mean_when_lambda_zero():
    torch.manual_seed(5)
    X = torch.randn(2_000)
    rho = WangTransformRisk(lam=0.0)
    val = rho(X).item()
    assert abs(val - (-X.mean().item())) < 1e-3


def test_wang_transform_increases_with_lambda():
    torch.manual_seed(6)
    X = torch.randn(5_000) - 0.5
    base = WangTransformRisk(lam=0.0)(X).item()
    risky = WangTransformRisk(lam=1.0)(X).item()
    assert risky > base


def test_spectral_weights_sum_to_one():
    weights = torch.linspace(0.5, 1.5, 1000)
    rho = SpectralRisk(weights)
    assert abs(rho.weights.sum().item() - 1.0) < 1e-6
