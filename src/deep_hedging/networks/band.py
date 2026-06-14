"""No-Transaction Band Network (extension).

Implements the architecture of Imaki, Imajo, Ito, Minami & Nakagawa,
"No-Transaction Band Network: A Neural Network Architecture for
Efficient Deep Hedging" (Journal of Financial Data Science, 2023;
arXiv:2103.01775), eqs. (12)-(13), generalised to ``d`` hedging
instruments.

The network outputs a *no-trade band* per step and instrument instead
of the holding itself:

    (b_l_k, b_u_k) = NN_k(I_k)              (input EXCLUDES delta_{k-1})
    delta_k        = clamp(delta_{k-1}, b_l_k, b_u_k)

Removing the previous holding from the network input removes the
"action dependence" that makes vanilla deep hedging slow to optimise
under transaction costs: the gradient of the band edges no longer has
to flow through a 30-step chain of holdings.

Practical details from the paper that we follow:

* band half-widths pass through ``LeakyReLU(0.01)`` so they are
  (softly) non-negative but gradients flow when the optimiser pushes
  them negative;
* the clamp itself gets a small slope in the clamped regions during
  training (``leaky_clamp``) so gradients flow to the edges, and the
  exact hard clamp is used in ``eval()`` mode;
* an inverted band (``b_l > b_u``) resolves to the band midpoint.

Two centring modes:

* ``"free"`` (default): each step's network outputs ``3d`` numbers --
  a free band centre ``m`` and two half-widths.  Used for markets
  without a cheap model delta (e.g. Heston with a variance swap).
* ``"feature"``: the centres are supplied as the LAST ``d`` columns of
  the feature tensor (e.g. precomputed Black-Scholes deltas) and are
  excluded from the network input; the network outputs ``2d``
  half-widths around them.  This is the paper-faithful configuration
  for the d=1 Black-Scholes setting.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from deep_hedging.networks.feedforward import FeedForwardBlock


def leaky_clamp(
    x: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    slope: float = 0.01,
) -> torch.Tensor:
    """``clamp(x, lo, hi)`` with slope ``slope`` outside the band.

    Assumes ``lo <= hi`` elementwise; resolve inverted bands before
    calling.  With ``slope = 0`` this is the exact hard clamp.
    """
    below = lo + slope * (x - lo)
    above = hi + slope * (x - hi)
    return torch.where(x < lo, below, torch.where(x > hi, above, x))


class NoTransactionBandStrategy(nn.Module):
    """Per-step no-transaction-band hedging strategy.

    Parameters
    ----------
    n_steps : number of trading dates.
    feature_dim : total feature dimension per step.  In ``"feature"``
        centring mode the last ``d`` columns are the band centres and
        only the first ``feature_dim - d`` enter the network.
    d : number of hedging instruments.
    hidden_dims : hidden sizes of each step's network (paper default
        ``d + 15`` as in the base architecture).
    band_center : ``"free"`` or ``"feature"`` (see module docstring).
    leaky_slope : negative slope of the LeakyReLU on half-widths.
    clamp_slope : outside-band slope of the training-time clamp.
    """

    def __init__(
        self,
        n_steps: int,
        feature_dim: int,
        d: int,
        hidden_dims: tuple[int, int] = (None, None),  # type: ignore[assignment]
        band_center: str = "free",
        normalisation: str = "batch",
        leaky_slope: float = 0.01,
        clamp_slope: float = 0.01,
    ) -> None:
        super().__init__()
        if band_center not in {"free", "feature"}:
            raise ValueError(f"Unknown band_center '{band_center}'")
        if band_center == "feature" and feature_dim <= d:
            raise ValueError(
                "'feature' centring needs feature_dim > d (last d columns "
                "are the centres)"
            )
        if hidden_dims == (None, None):
            hidden_dims = (d + 15, d + 15)

        self.n_steps = n_steps
        self.feature_dim = feature_dim
        self.d = d
        self.band_center = band_center
        self.clamp_slope = clamp_slope
        self.half_width_act = nn.LeakyReLU(leaky_slope)

        in_dim = feature_dim - (d if band_center == "feature" else 0)
        out_dim = 2 * d + (d if band_center == "free" else 0)
        self.blocks = nn.ModuleList(
            [
                FeedForwardBlock(
                    in_dim=in_dim,
                    out_dim=out_dim,
                    hidden_dims=hidden_dims,
                    normalisation=normalisation,
                )
                for _ in range(n_steps)
            ]
        )

    def _band_at_step(
        self, k: int, i_k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Band edges ``(b_l, b_u)`` at step ``k`` (no holding recursion)."""
        if self.band_center == "feature":
            center = i_k[:, -self.d:]
            y = self.blocks[k](i_k[:, : -self.d])
            h_lo = self.half_width_act(y[:, : self.d])
            h_hi = self.half_width_act(y[:, self.d:])
        else:
            y = self.blocks[k](i_k)
            center = y[:, : self.d]
            h_lo = self.half_width_act(y[:, self.d: 2 * self.d])
            h_hi = self.half_width_act(y[:, 2 * self.d:])
        return center - h_lo, center + h_hi

    def forward(
        self, features: torch.Tensor, batch_first: bool = True
    ) -> torch.Tensor:
        if not batch_first:
            features = features.transpose(0, 1)
        n_paths, n_steps, _ = features.shape
        if n_steps != self.n_steps:
            raise ValueError(
                f"feature tensor has {n_steps} time-steps, expected {self.n_steps}"
            )
        out = features.new_zeros((n_paths, n_steps, self.d))
        prev_delta = features.new_zeros((n_paths, self.d))
        slope = self.clamp_slope if self.training else 0.0
        for k in range(n_steps):
            b_l, b_u = self._band_at_step(k, features[:, k, :])
            inverted = b_l > b_u
            mid = 0.5 * (b_l + b_u)
            lo = torch.where(inverted, mid, b_l)
            hi = torch.where(inverted, mid, b_u)
            delta_k = leaky_clamp(prev_delta, lo, hi, slope=slope)
            out[:, k, :] = delta_k
            prev_delta = delta_k
        return out

    @torch.no_grad()
    def bands(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Band edges over all steps, shape ``(n_paths, n_steps, d)`` each.

        The band itself does not depend on the holding recursion, so this
        is a pure per-step map -- handy for visualisation.
        """
        n_paths, n_steps, _ = features.shape
        b_l = features.new_zeros((n_paths, n_steps, self.d))
        b_u = features.new_zeros((n_paths, n_steps, self.d))
        for k in range(n_steps):
            lo, hi = self._band_at_step(k, features[:, k, :])
            inverted = lo > hi
            mid = 0.5 * (lo + hi)
            b_l[:, k, :] = torch.where(inverted, mid, lo)
            b_u[:, k, :] = torch.where(inverted, mid, hi)
        return b_l, b_u


__all__ = ["NoTransactionBandStrategy", "leaky_clamp"]
