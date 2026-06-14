"""Transaction-cost functions.

Section 2.2 of Buehler et al. (2019): every change ``n = delta_k - delta_{k-1}``
of the holdings incurs a non-negative, normalised, upper-semi-continuous cost
``c_k(n)``.  The article lists three canonical forms (p. 1274):

* Proportional:  ``c_k(n) = sum_i eps^i * S_k^i * |n^i|``.
* Fixed:         ``c_k(n) = sum_i eps^i * 1_{|n^i| >= eps_min}``.
* Cross-asset (Black-Scholes vega) example given for the case where
  ``S^1`` is the spot and the remaining instruments are options on it.

The full cost accumulated up to maturity is

    C_T(delta) = sum_{k=0}^{n} c_k(delta_k - delta_{k-1}),

with boundary conditions ``delta_{-1} = delta_n = 0`` (the second one
enforces full liquidation at the terminal date).
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class CostFunction(nn.Module, ABC):
    """Abstract per-step cost.

    Sub-classes implement ``step_cost(trade, price)`` returning a non-negative
    tensor of shape ``(n_paths,)``.  The convenience method ``total_cost``
    aggregates the cost over the full trading horizon, including the
    liquidation step at maturity.
    """

    @abstractmethod
    def step_cost(self, trade: torch.Tensor, price: torch.Tensor) -> torch.Tensor:
        """Compute the cost of trading ``trade`` units at price ``price``.

        ``trade``: (n_paths, d) signed change in holdings.
        ``price``: (n_paths, d) current mid-prices.
        Returns a (n_paths,) tensor.
        """

    def total_cost(
        self, holdings: torch.Tensor, prices: torch.Tensor
    ) -> torch.Tensor:
        """Total transaction cost over the trading horizon.

        ``holdings``: (n_paths, n_steps, d) hedging positions ``delta_k`` for
            ``k = 0, ..., n - 1``.
        ``prices``: (n_paths, n_steps + 1, d) underlying mid-prices for
            ``k = 0, ..., n``.

        Includes:
        * trade at ``k = 0`` from ``delta_{-1} = 0`` to ``delta_0`` at price ``S_0``,
        * trades ``delta_{k-1} -> delta_k`` for ``k = 1, ..., n - 1`` at ``S_k``,
        * full liquidation ``delta_{n-1} -> 0`` at price ``S_n``.
        """
        n_paths, n_steps, d = holdings.shape
        if prices.shape[1] != n_steps + 1:
            raise ValueError(
                f"prices must have {n_steps + 1} time-steps; got {prices.shape[1]}"
            )

        total = holdings.new_zeros(n_paths)
        prev = holdings.new_zeros((n_paths, d))
        for k in range(n_steps):
            trade = holdings[:, k, :] - prev
            total = total + self.step_cost(trade, prices[:, k, :])
            prev = holdings[:, k, :]
        # Final liquidation at maturity:
        total = total + self.step_cost(-prev, prices[:, n_steps, :])
        return total


class NoCost(CostFunction):
    """Zero transaction cost (frictionless market)."""

    def step_cost(self, trade: torch.Tensor, price: torch.Tensor) -> torch.Tensor:
        return trade.new_zeros(trade.shape[0])


class ProportionalCost(CostFunction):
    """``c_k(n) = sum_i eps^i * S_k^i * |n^i|``.

    ``epsilon`` is either a scalar (same rate on all assets) or a 1D tensor of
    length ``d``.
    """

    def __init__(self, epsilon: float | torch.Tensor):
        super().__init__()
        if isinstance(epsilon, torch.Tensor):
            eps = epsilon.float()
        else:
            eps = torch.tensor(float(epsilon))
        self.register_buffer("epsilon", eps)

    def step_cost(self, trade: torch.Tensor, price: torch.Tensor) -> torch.Tensor:
        return (self.epsilon * price * trade.abs()).sum(dim=-1)

    def total_cost(
        self, holdings: torch.Tensor, prices: torch.Tensor
    ) -> torch.Tensor:
        """Vectorised total cost over the trading horizon (no Python loop)."""
        n_paths, n_steps, d = holdings.shape
        if prices.shape[1] != n_steps + 1:
            raise ValueError(
                f"prices must have {n_steps + 1} time-steps; got {prices.shape[1]}"
            )
        zero = holdings.new_zeros((n_paths, 1, d))
        # trades_k = delta_k - delta_{k-1} for k = 0..n-1, plus -delta_{n-1} at maturity
        delta_prev = torch.cat([zero, holdings[:, :-1, :]], dim=1)
        trades_mid = holdings - delta_prev                       # (N, n, d)
        trades_terminal = -holdings[:, -1:, :]                    # (N, 1, d)
        trades = torch.cat([trades_mid, trades_terminal], dim=1)  # (N, n+1, d)
        cost = (self.epsilon * prices * trades.abs()).sum(dim=-1).sum(dim=-1)
        return cost


class FixedCost(CostFunction):
    """``c_k(n) = sum_i fee^i * 1_{|n^i| >= threshold}``.

    A non-differentiable indicator is approximated by a sharp sigmoid so that
    the loss remains usable inside autograd; the sharpness is controlled by
    ``temperature``.
    """

    def __init__(
        self,
        fee: float | torch.Tensor,
        threshold: float = 1e-3,
        temperature: float = 1e3,
    ):
        super().__init__()
        if isinstance(fee, torch.Tensor):
            f = fee.float()
        else:
            f = torch.tensor(float(fee))
        self.register_buffer("fee", f)
        self.threshold = float(threshold)
        self.temperature = float(temperature)

    def step_cost(self, trade: torch.Tensor, price: torch.Tensor) -> torch.Tensor:
        indicator = torch.sigmoid(self.temperature * (trade.abs() - self.threshold))
        return (self.fee * indicator).sum(dim=-1)


class BSVegaCost(CostFunction):
    """Cross-asset proportional cost involving Black-Scholes deltas and vegas.

    Equation between Remark 1 and Section 2.3 of the article (p. 1274):

        c_k(n) = c^1_k S^1_k * |1 + sum_{i>=2} Delta^i_k * n^i / n^1|
               + v_k S^1_k * |sum_{i>=2} Vega^i_k * n^i|

    For our usage in the Heston experiment the second hedging instrument is a
    variance swap rather than an option on ``S^1``, so this cost model is
    primarily provided for completeness and not used in the main experiments.
    """

    def __init__(
        self,
        c1: float,
        v: float,
        delta_grid: torch.Tensor,
        vega_grid: torch.Tensor,
    ):
        super().__init__()
        self.register_buffer("c1", torch.tensor(float(c1)))
        self.register_buffer("v", torch.tensor(float(v)))
        self.register_buffer("delta_grid", delta_grid.float())
        self.register_buffer("vega_grid", vega_grid.float())

    def step_cost(self, trade: torch.Tensor, price: torch.Tensor) -> torch.Tensor:
        n1 = trade[..., 0]
        rest = trade[..., 1:]
        # Floor |n1| at 1e-8 (matches step-detection scale of FixedCost). A
        # bare additive +1e-9 inflates delta_term when the spot trade
        # vanishes; torch.clamp gives a stable plateau instead.
        n1_safe = torch.clamp(n1.abs(), min=1e-8)
        delta_term = 1.0 + (self.delta_grid * rest).sum(dim=-1) / n1_safe
        vega_term = (self.vega_grid * rest).sum(dim=-1)
        s1 = price[..., 0]
        return self.c1 * s1 * delta_term.abs() + self.v * s1 * vega_term.abs()


__all__ = ["CostFunction", "NoCost", "ProportionalCost", "FixedCost", "BSVegaCost"]
