"""Spectral / distortion risk measures (extension).

A spectral risk measure (Acerbi 2002) is defined by a non-decreasing
risk-spectrum ``phi : [0, 1] -> R_+`` integrating to one,

    rho(X) = - int_0^1 phi(u) * F_X^{-1}(u) du,

and is convex, monotone, cash-invariant and law-invariant.  Special cases:

* ``CVaR_alpha``: ``phi(u) = 1/(1-alpha) * 1_{u > alpha}``.
* Wang transform of parameter ``lambda``: ``phi(u) = phi(u; lambda)``
  with the distortion function ``eta(u) = Phi(Phi^{-1}(u) - lambda)``;
  ``phi`` is its density, i.e. ``phi(u) = eta'(u)``.

We estimate ``rho(X)`` empirically by sorting the batch, computing the
spectrum weights on the order statistics, and forming the negative weighted
average.  ``torch.sort`` is differentiable with respect to the values, so the
estimator remains gradient-friendly.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn


def _ndtri(u: torch.Tensor) -> torch.Tensor:
    """Stable inverse standard-normal CDF."""
    eps = 1e-6
    u = torch.clamp(u, eps, 1.0 - eps)
    return torch.special.ndtri(u)


def wang_weights(n: int, lam: float, device=None, dtype=torch.float32) -> torch.Tensor:
    """Risk-spectrum weights for the Wang transform with parameter ``lambda``.

    For an asset position ``X`` (positive = good) we use the concave distortion
    ``eta(u) = Phi(Phi^{-1}(u) + lambda)``.  Its derivative
    ``phi(u) = exp(-lambda * Phi^{-1}(u) - lambda^2 / 2)`` is non-increasing
    in ``u``, putting heavier weight on the lower (loss) tail for ``lambda > 0``.
    """
    u_hi = torch.arange(1, n + 1, device=device, dtype=dtype) / n
    u_lo = torch.arange(0, n, device=device, dtype=dtype) / n
    eta_hi = 0.5 * (1.0 + torch.erf((_ndtri(u_hi) + lam) / math.sqrt(2.0)))
    eta_lo = 0.5 * (1.0 + torch.erf((_ndtri(u_lo) + lam) / math.sqrt(2.0)))
    w = eta_hi - eta_lo
    return w / w.sum()


class SpectralRisk(nn.Module):
    """Spectral risk measure with a fixed pre-computed weight vector."""

    def __init__(self, weights: torch.Tensor):
        super().__init__()
        if weights.ndim != 1:
            raise ValueError("weights must be a 1D tensor")
        self.register_buffer("weights", weights / weights.sum())

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        X = X.reshape(-1)
        if X.numel() != self.weights.numel():
            raise ValueError(
                f"Spectrum length {self.weights.numel()} differs from batch size {X.numel()}"
            )
        X_sorted, _ = torch.sort(X)
        return -(self.weights * X_sorted).sum()


class WangTransformRisk(nn.Module):
    """Distortion risk measure under the Wang transform of parameter ``lambda``.

    Weights are computed on the fly for the current batch size, so the
    estimator works for any ``X`` shape.
    """

    def __init__(self, lam: float):
        super().__init__()
        self.lam = float(lam)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        X = X.reshape(-1)
        weights = wang_weights(X.numel(), self.lam, device=X.device, dtype=X.dtype)
        X_sorted, _ = torch.sort(X)
        return -(weights * X_sorted).sum()


__all__ = ["SpectralRisk", "WangTransformRisk", "wang_weights"]
