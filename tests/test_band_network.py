"""Tests for the No-Transaction Band Network (Imaki et al. 2023)."""
from __future__ import annotations

import pytest
import torch

from deep_hedging.networks import NoTransactionBandStrategy, leaky_clamp


def test_output_shape_d2():
    """NTB supports d=2 (the open multi-instrument case)."""
    torch.manual_seed(0)
    strat = NoTransactionBandStrategy(n_steps=6, feature_dim=2, d=2)
    out = strat(torch.randn(32, 6, 2))
    assert out.shape == (32, 6, 2)


def test_bands_consistent_with_forward():
    """In eval mode, forward() holdings always lie inside bands()."""
    torch.manual_seed(0)
    strat = NoTransactionBandStrategy(n_steps=5, feature_dim=2, d=2)
    strat.eval()
    x = torch.randn(64, 5, 2)
    with torch.no_grad():
        out = strat(x)
    b_l, b_u = strat.bands(x)
    assert bool((out >= b_l - 1e-6).all())
    assert bool((out <= b_u + 1e-6).all())


def test_band_ordering_after_inversion_fix():
    """bands() never returns b_l > b_u (inverted bands collapse to mid)."""
    torch.manual_seed(3)
    strat = NoTransactionBandStrategy(n_steps=4, feature_dim=2, d=2)
    b_l, b_u = strat.bands(torch.randn(128, 4, 2))
    assert bool((b_l <= b_u + 1e-8).all())


def test_no_trade_when_inside_band_eval_mode():
    """Eval-mode semantics: delta unchanged while inside the band.

    With delta_{-1} = 0 and bands containing 0 at step 0, the holding
    must remain exactly 0 (the point of the no-trade region).
    """
    torch.manual_seed(0)
    strat = NoTransactionBandStrategy(n_steps=3, feature_dim=2, d=1)
    strat.eval()
    x = torch.randn(256, 3, 2)
    with torch.no_grad():
        out = strat(x)
    b_l, b_u = strat.bands(x)
    inside0 = (b_l[:, 0, 0] <= 0.0) & (b_u[:, 0, 0] >= 0.0)
    if bool(inside0.any()):
        assert bool((out[inside0, 0, 0] == 0.0).all())
    clamped = ~inside0
    if bool(clamped.any()):
        edges = torch.where(b_l[clamped, 0, 0] > 0.0,
                            b_l[clamped, 0, 0], b_u[clamped, 0, 0])
        assert torch.allclose(out[clamped, 0, 0], edges, atol=1e-6)


def test_gradient_reaches_every_block():
    """Training-mode leaky clamp lets gradients reach all per-step blocks."""
    torch.manual_seed(0)
    n_steps = 5
    strat = NoTransactionBandStrategy(n_steps=n_steps, feature_dim=2, d=2)
    strat.train()
    out = strat(torch.randn(64, n_steps, 2))
    (out ** 2).sum().backward()
    for k, block in enumerate(strat.blocks):
        g = sum(p.grad.abs().sum().item() for p in block.parameters()
                if p.grad is not None)
        assert g > 0, f"block {k} has zero gradient"


def test_feature_centered_mode_translates_with_center():
    """'feature' centring: the centre columns do not enter the network, so
    shifting them by a constant shifts both band edges by exactly that
    constant."""
    torch.manual_seed(0)
    n_paths, n_steps, d = 64, 4, 1
    strat = NoTransactionBandStrategy(
        n_steps=n_steps, feature_dim=2, d=d, band_center="feature",
    )
    strat.eval()
    feats = torch.randn(n_paths, n_steps, 1)
    centers = torch.randn(n_paths, n_steps, d)
    x = torch.cat([feats, centers], dim=-1)
    x_shift = torch.cat([feats, centers + 3.0], dim=-1)
    b_l, b_u = strat.bands(x)
    b_l2, b_u2 = strat.bands(x_shift)
    assert torch.allclose(b_l2, b_l + 3.0, atol=1e-5)
    assert torch.allclose(b_u2, b_u + 3.0, atol=1e-5)


def test_feature_centered_requires_room_for_centers():
    with pytest.raises(ValueError):
        NoTransactionBandStrategy(n_steps=3, feature_dim=1, d=1,
                                  band_center="feature")


def test_rejects_wrong_n_steps():
    strat = NoTransactionBandStrategy(n_steps=5, feature_dim=2, d=1)
    with pytest.raises(ValueError):
        strat(torch.randn(4, 3, 2))


def test_leaky_clamp_matches_hard_clamp_at_zero_slope():
    x = torch.linspace(-2, 2, 41)
    lo = torch.full_like(x, -0.5)
    hi = torch.full_like(x, 0.7)
    assert torch.allclose(leaky_clamp(x, lo, hi, slope=0.0),
                          torch.clamp(x, -0.5, 0.7))


def test_leaky_clamp_has_slope_outside():
    x = torch.tensor([-2.0, 2.0])
    lo = torch.zeros(2)
    hi = torch.ones(2) * 0.5
    y = leaky_clamp(x, lo, hi, slope=0.1)
    assert torch.allclose(y, torch.tensor([-0.2, 0.65]))
