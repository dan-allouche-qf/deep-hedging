"""Generic optimized-certainty-equivalent (OCE) risk measure.

Equation (6) of Buehler et al. (2019):

    rho(X) = inf_w { w + E[ ell(-X - w) ] }

with a non-decreasing, continuous, convex loss function ``ell``.  The infimum
is parametrised by an ``nn.Parameter`` ``w`` and optimised jointly with the
strategy network through stochastic gradient descent.
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn


class OCERisk(nn.Module):
    """Generic OCE wrapper.

    Parameters
    ----------
    loss : a callable ``ell : R -> R`` (broadcast-compatible PyTorch op).
    w_init : initial value of the auxiliary parameter.
    """

    def __init__(self, loss: Callable[[torch.Tensor], torch.Tensor], w_init: float = 0.0):
        super().__init__()
        self.loss = loss
        self.w = nn.Parameter(torch.tensor(float(w_init)))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.w + self.loss(-X - self.w).mean()


__all__ = ["OCERisk"]
