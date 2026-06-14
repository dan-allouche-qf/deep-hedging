"""Average value-at-risk (a.k.a. CVaR / expected shortfall).

Equation (28) of Buehler et al. (2019):

    rho(X) = (1 / (1 - alpha)) * int_alpha^1 VaR_gamma(X) dgamma

We use the Rockafellar-Uryasev / OCE representation (Example 3, p. 1277):

    rho(X) = inf_w { w + E[ ell(-X - w) ] }  with  ell(x) = (1 / (1 - alpha)) * max(x, 0).

The infimum is taken jointly with the network parameters via stochastic
gradient descent.  ``w`` is an ``nn.Parameter`` so that ``optimizer.step``
updates it together with the strategy weights, exactly as prescribed in
Section 4.3 (the parameter space is ``Theta = R x Theta_M``).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class CVaR(nn.Module):
    """OCE/Rockafellar-Uryasev parametrisation of the average VaR at level alpha."""

    def __init__(self, alpha: float, w_init: float = 0.0):
        super().__init__()
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie in (0, 1)")
        self.alpha = alpha
        self.w = nn.Parameter(torch.tensor(float(w_init)))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        return self.w + torch.relu(-X - self.w).mean() / (1.0 - self.alpha)

    @torch.no_grad()
    def empirical(self, X: torch.Tensor) -> torch.Tensor:
        """Empirical sample CVaR (no optimisation over ``w``).

        Sorts ``X`` ascending and averages the worst ``(1 - alpha)`` fraction.
        Useful for evaluation and for sanity checks of the parametric form.
        """
        X_sorted, _ = torch.sort(X.flatten())
        n = X_sorted.numel()
        k = max(1, int(math.floor((1.0 - self.alpha) * n)))
        return -X_sorted[:k].mean()


__all__ = ["CVaR"]
