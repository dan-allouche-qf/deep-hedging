"""Mean-squared / variance-optimal hedging objective.

Section 5.4 of Buehler et al. (2019) selects ``ell(x) = x^2`` in equation (4)
with ``p_0 = q`` (the risk-neutral price); the optimisation problem becomes a
plain mean-squared-error on the terminal hedging error.  This is the loss
function used in the high-dimensional 5-Heston experiment.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class MeanVariance(nn.Module):
    """``rho(X) = E[X^2]`` (mean-squared loss on the hedging error)."""

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return torch.mean(X**2)


__all__ = ["MeanVariance"]
