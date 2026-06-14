"""Sanity tests for the transaction-cost modules."""
from __future__ import annotations

import torch

from deep_hedging.costs import NoCost, ProportionalCost, FixedCost


def _dummy_holdings_prices(n_paths=4, n_steps=3, d=2, value=1.0):
    holdings = torch.full((n_paths, n_steps, d), float(value))
    prices = torch.full((n_paths, n_steps + 1, d), 100.0)
    return holdings, prices


def test_no_cost_is_zero():
    h, p = _dummy_holdings_prices()
    c = NoCost()
    total = c.total_cost(h, p)
    assert torch.allclose(total, torch.zeros_like(total))


def test_proportional_zero_when_no_trades():
    h, p = _dummy_holdings_prices(value=0.0)
    c = ProportionalCost(epsilon=0.01)
    total = c.total_cost(h, p)
    assert torch.allclose(total, torch.zeros_like(total), atol=1e-8)


def test_proportional_open_close_round_trip():
    """Open delta=1 at t0, hold, close at maturity.

    Step costs: |1 - 0| * 100 * 0.01 = 1 at k=0; 0 in middle; |0 - 1| * 100 * 0.01 = 1 at maturity.
    Total = 2.
    """
    n_paths, n_steps, d = 5, 4, 1
    holdings = torch.ones((n_paths, n_steps, d))
    prices = torch.full((n_paths, n_steps + 1, d), 100.0)
    c = ProportionalCost(epsilon=0.01)
    total = c.total_cost(holdings, prices)
    assert torch.allclose(total, torch.full_like(total, 2.0))


def test_proportional_d2_decoupled():
    """Costs add across assets."""
    n_paths, n_steps, d = 2, 2, 2
    holdings = torch.ones((n_paths, n_steps, d))
    prices = torch.full((n_paths, n_steps + 1, d), 100.0)
    eps = torch.tensor([0.01, 0.02])
    c = ProportionalCost(epsilon=eps)
    total = c.total_cost(holdings, prices)
    # Each asset opens and closes once = 2*100*epsilon[i] per asset
    expected = (2.0 * 100.0 * eps).sum().expand(n_paths)
    assert torch.allclose(total, expected)


def test_fixed_cost_triggers_above_threshold():
    n_paths, n_steps, d = 3, 2, 1
    holdings = torch.full((n_paths, n_steps, d), 1.0)
    prices = torch.ones((n_paths, n_steps + 1, d))
    c = FixedCost(fee=0.5, threshold=0.1, temperature=1e4)
    total = c.total_cost(holdings, prices)
    # Trades: open (1-0=1), hold (1-1=0), liquidation (0-1=-1) -> two triggers
    expected = 2.0 * 0.5
    assert (total - expected).abs().max() < 0.05
