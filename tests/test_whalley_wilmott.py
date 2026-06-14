"""Tests for the closed-form Whalley-Wilmott band hedge."""
from __future__ import annotations

import numpy as np
import torch

from deep_hedging.benchmarks import WhalleyWilmottBandHedge, bs_call_gamma
from deep_hedging.markets import bs_call_delta

K, T, SIGMA, LAM = 100.0, 30.0 / 365.0, 0.2, 1.0


def _features(n_paths: int, n_steps: int, seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    log_s = np.log(100.0) + 0.02 * rng.standard_normal((n_paths, n_steps)).cumsum(axis=1)
    return torch.from_numpy(log_s[..., None]).float()


def test_half_width_scales_as_eps_to_one_third():
    """w proportional to eps^{1/3} (Whalley-Wilmott 1997)."""
    hedge1 = WhalleyWilmottBandHedge(K, T, SIGMA, LAM, epsilon=1e-3, n_steps=10)
    hedge8 = WhalleyWilmottBandHedge(K, T, SIGMA, LAM, epsilon=8e-3, n_steps=10)
    S = np.array([95.0, 100.0, 105.0])
    w1 = hedge1.half_width(S, tau=0.05)
    w8 = hedge8.half_width(S, tau=0.05)
    np.testing.assert_allclose(w8 / w1, 2.0, rtol=1e-12)  # 8^{1/3} = 2


def test_half_width_scales_as_gamma_to_two_thirds():
    hedge = WhalleyWilmottBandHedge(K, T, SIGMA, LAM, epsilon=1e-3, n_steps=10)
    S = np.array([100.0])
    tau_a, tau_b = 0.08, 0.02
    g_a = bs_call_gamma(S, K, tau_a, SIGMA)
    g_b = bs_call_gamma(S, K, tau_b, SIGMA)
    w_a = hedge.half_width(S, tau_a)
    w_b = hedge.half_width(S, tau_b)
    np.testing.assert_allclose(w_b / w_a, (g_b / g_a) ** (2.0 / 3.0), rtol=1e-10)


def test_zero_cost_reduces_to_delta_hedge():
    """eps = 0 collapses the band: the WW hedge IS the BS delta hedge."""
    n_paths, n_steps = 128, 15
    hedge = WhalleyWilmottBandHedge(K, T, SIGMA, LAM, epsilon=0.0, n_steps=n_steps)
    feats = _features(n_paths, n_steps)
    out = hedge(feats).numpy()[..., 0]
    S = np.exp(feats.numpy()[..., 0].astype(np.float64))
    t_grid = np.linspace(0.0, T, n_steps + 1)[:-1]
    for k in range(n_steps):
        expected = np.asarray(bs_call_delta(S[:, k], K, T - t_grid[k], SIGMA))
        # the module returns float32 holdings; compare at that precision
        np.testing.assert_allclose(out[:, k], expected, rtol=0, atol=1e-6)


def test_turnover_below_delta_hedge_for_positive_cost():
    """The band hedge trades strictly less than the bare delta hedge."""
    n_paths, n_steps = 256, 20
    feats = _features(n_paths, n_steps, seed=1)
    ww = WhalleyWilmottBandHedge(K, T, SIGMA, LAM, epsilon=5e-3, n_steps=n_steps)
    bare = WhalleyWilmottBandHedge(K, T, SIGMA, LAM, epsilon=0.0, n_steps=n_steps)
    h_ww = ww(feats).numpy()[..., 0]
    h_bs = bare(feats).numpy()[..., 0]

    def turnover(h):
        zero = np.zeros((h.shape[0], 1))
        steps = np.abs(np.diff(np.concatenate([zero, h], axis=1), axis=1)).sum()
        return steps

    assert turnover(h_ww) < turnover(h_bs)


def test_forward_shape_contract():
    hedge = WhalleyWilmottBandHedge(K, T, SIGMA, LAM, epsilon=1e-3, n_steps=12)
    out = hedge(_features(8, 12))
    assert out.shape == (8, 12, 1)
