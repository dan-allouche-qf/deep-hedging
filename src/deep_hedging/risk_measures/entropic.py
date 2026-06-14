"""Entropic risk measure.

Equation (5) of Buehler et al. (2019):

    rho(X) = (1 / lambda) * log E[ exp(-lambda * X) ]

By Lemma 3.4 the entropic risk measure is the OCE associated to
``ell(x) = exp(lambda x) - (1 + log(lambda)) / lambda`` (Example 2) and the
corresponding indifference price coincides with the exponential-utility
indifference price.  In numerical experiments we evaluate the entropic risk
directly via a numerically stable ``logsumexp``.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


class EntropicRisk(nn.Module):
    """``rho(X) = (1/lambda) log E[exp(-lambda X)]``."""

    def __init__(self, lam: float):
        super().__init__()
        if lam <= 0.0:
            raise ValueError("lambda must be > 0")
        self.lam = float(lam)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        X = X.reshape(-1)
        n = X.numel()
        # log E[exp(-lam X)] = logsumexp(-lam X) - log(n)
        lse = torch.logsumexp(-self.lam * X, dim=0)
        return (lse - math.log(n)) / self.lam


__all__ = ["EntropicRisk"]
