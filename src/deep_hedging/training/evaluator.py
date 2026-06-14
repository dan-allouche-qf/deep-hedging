"""Out-of-sample evaluation utilities.

Computes the terminal hedging error, basic summary statistics (mean, std,
CVaR at several levels) and provides hooks to compute the holdings at any
time-step for plotting purposes (e.g. the delta-surface figures of the
article).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.nn as nn


def _to_device(x: torch.Tensor, device: torch.device) -> torch.Tensor:
    return x.to(device, non_blocking=True)


@dataclass
class EvalReport:
    pnl: torch.Tensor
    holdings: torch.Tensor
    cost: torch.Tensor
    summary: dict[str, float] = field(default_factory=dict)


class Evaluator:
    """Compute out-of-sample P&L, hedging error and summary statistics."""

    def __init__(self, device: str | torch.device = "auto"):
        if isinstance(device, str):
            if device == "auto":
                if torch.cuda.is_available():
                    device = "cuda"
                elif torch.backends.mps.is_available():
                    device = "mps"
                else:
                    device = "cpu"
            device = torch.device(device)
        self.device = device

    @torch.no_grad()
    def evaluate(
        self,
        strategy: nn.Module,
        features: torch.Tensor,
        prices: torch.Tensor,
        payoff: torch.Tensor,
        cost_fn: nn.Module,
        risk_measure: nn.Module | None = None,
        p0: float = 0.0,
        cvar_levels: tuple[float, ...] = (0.5, 0.95, 0.99),
        use_train_bn: bool = True,
    ) -> EvalReport:
        """Evaluate ``strategy`` out-of-sample.

        ``use_train_bn=True`` keeps the network in training mode (with
        ``torch.no_grad``) so that batch normalisation layers use **batch
        statistics** from the evaluation set rather than the moving
        averages collected during training.  This is necessary for the
        semi-recurrent architecture, where running statistics computed
        on a non-stationary mini-batch distribution (because each step
        feeds back into the next) drift far from the true converged
        distribution and produce nonsense holdings at evaluation time.
        """
        strategy = strategy.to(self.device)
        cost_fn = cost_fn.to(self.device)
        if risk_measure is not None:
            risk_measure = risk_measure.to(self.device)
        if use_train_bn:
            strategy.train()
        else:
            strategy.eval()

        features = _to_device(features, self.device)
        prices = _to_device(prices, self.device)
        payoff = _to_device(payoff, self.device)

        holdings = strategy(features)
        s_diff = prices[:, 1:, :] - prices[:, :-1, :]
        gains = (holdings * s_diff).sum(dim=(1, 2))
        cost = cost_fn.total_cost(holdings, prices)
        pnl = -payoff + p0 + gains - cost

        summary: dict[str, float] = {
            "mean": float(pnl.mean().detach().cpu()),
            "std": float(pnl.std().detach().cpu()),
            "var": float(pnl.var().detach().cpu()),
            "mse": float((pnl**2).mean().detach().cpu()),
            "mean_loss": float((-pnl).mean().detach().cpu()),
            "mean_abs": float(pnl.abs().mean().detach().cpu()),
            "mean_cost": float(cost.mean().detach().cpu()),
        }
        if risk_measure is not None:
            summary["risk"] = float(risk_measure(pnl).detach().cpu())

        flat = pnl.detach().cpu().flatten()
        sorted_flat, _ = torch.sort(flat)
        n = sorted_flat.numel()
        for alpha in cvar_levels:
            k = max(1, int(math.floor((1.0 - alpha) * n)))
            summary[f"cvar_{alpha:.2f}"] = float(-sorted_flat[:k].mean())
            summary[f"var_{alpha:.2f}"] = float(-sorted_flat[k - 1])

        return EvalReport(
            pnl=pnl.detach().cpu(),
            holdings=holdings.detach().cpu(),
            cost=cost.detach().cpu(),
            summary=summary,
        )

    @torch.no_grad()
    def delta_surface(
        self,
        strategy: nn.Module,
        k: int,
        s_grid: torch.Tensor,
        v_grid: torch.Tensor,
        feature_builder: Any,
        prev_delta: torch.Tensor | None = None,
        use_train_bn: bool = True,
    ) -> torch.Tensor:
        """Evaluate ``delta^theta_k(I_k)`` on a 2-D grid of states (S, V).

        ``feature_builder`` is a callable returning the per-step feature
        vector ``I_k`` from ``(s, v)``.  ``use_train_bn=True`` keeps the
        network in training mode so that BN uses batch statistics from
        the grid (see ``evaluate`` for rationale).
        """
        strategy = strategy.to(self.device)
        if use_train_bn:
            strategy.train()
        else:
            strategy.eval()
        SS, VV = torch.meshgrid(s_grid, v_grid, indexing="ij")
        flat_s = SS.reshape(-1)
        flat_v = VV.reshape(-1)
        n = flat_s.numel()
        i_k = feature_builder(flat_s, flat_v).to(self.device)
        if isinstance(strategy.blocks[k], nn.Module):
            block = strategy.blocks[k]
            if strategy.variant == "semi_recurrent":
                if prev_delta is None:
                    prev_delta = torch.zeros(n, strategy.d, device=self.device)
                x = torch.cat([i_k, prev_delta.to(self.device)], dim=-1)
            else:
                x = i_k
            delta = block(x)
        else:
            raise TypeError("delta_surface expects a HedgingStrategy with blocks list")
        return delta.detach().cpu().reshape(SS.shape + (strategy.d,))


__all__ = ["Evaluator", "EvalReport"]
