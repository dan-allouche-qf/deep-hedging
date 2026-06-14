"""Whalley-Wilmott asymptotic no-trade-band hedge (closed form).

Whalley & Wilmott (1997, Mathematical Finance 7(3), 307-324) derive the
asymptotically optimal hedging band for small proportional transaction
costs under exponential utility: trade only when the holding leaves the
band

    [ Delta_t - w_t,  Delta_t + w_t ],
    w_t = ( 3 c S_t Gamma_t^2 / (2 lam) )^{1/3},

where ``Delta`` and ``Gamma`` are the Black-Scholes greeks, ``c`` the
proportional cost rate (cost = c * S * |trade|, matching
``ProportionalCost``) and ``lam`` the absolute risk aversion of the
entropic utility.  See also Imaki et al. (2023), Remark 4.2, where the
same band is the asymptotic limit of the no-transaction-band network.

This module wraps the band recursion as an ``nn.Module`` with the same
``strategy(features) -> holdings`` contract as the learned strategies,
so it drops into the existing ``Evaluator``/``Trainer.terminal_pnl``
machinery as a training-free benchmark for Section 5.3b.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from deep_hedging.markets import bs_call_delta


def bs_call_gamma(
    S: np.ndarray | float,
    K: float,
    tau: np.ndarray | float,
    sigma: float,
) -> np.ndarray:
    """Black-Scholes call gamma, with the same tau floor as bs_call_delta."""
    S = np.asarray(S, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    eps = 1e-10
    tau_safe = np.where(tau > eps, tau, eps)
    vol = sigma * np.sqrt(tau_safe)
    d1 = (np.log(S / K) + 0.5 * sigma**2 * tau_safe) / vol
    pdf = np.exp(-0.5 * d1**2) / math.sqrt(2.0 * math.pi)
    gamma = pdf / (S * vol)
    return np.where(tau > eps, gamma, 0.0)


class WhalleyWilmottBandHedge(nn.Module):
    """Closed-form Whalley-Wilmott band hedge for a European call (d = 1).

    Parameters
    ----------
    K, T, sigma : option strike, maturity (years), BS volatility.
    lam : absolute risk aversion of the entropic utility.
    epsilon : proportional cost rate (``cost = epsilon * S * |trade|``).
    n_steps : number of trading dates; features are ``log S`` at those
        dates, shape ``(n_paths, n_steps, 1)``.
    """

    def __init__(
        self,
        K: float,
        T: float,
        sigma: float,
        lam: float,
        epsilon: float,
        n_steps: int,
    ) -> None:
        super().__init__()
        self.K = K
        self.T = T
        self.sigma = sigma
        self.lam = lam
        self.epsilon = epsilon
        self.n_steps = n_steps

    def half_width(self, S: np.ndarray, tau: np.ndarray) -> np.ndarray:
        gamma = bs_call_gamma(S, self.K, tau, self.sigma)
        return (1.5 * self.epsilon * S * gamma**2 / self.lam) ** (1.0 / 3.0)

    @torch.no_grad()
    def forward(self, features: torch.Tensor) -> torch.Tensor:
        n_paths, n_steps, _ = features.shape
        if n_steps != self.n_steps:
            raise ValueError(
                f"feature tensor has {n_steps} time-steps, expected {self.n_steps}"
            )
        S = np.exp(features[..., 0].cpu().numpy().astype(np.float64))
        t_grid = np.linspace(0.0, self.T, self.n_steps + 1)[:-1]
        tau = self.T - t_grid  # (n_steps,)

        out = np.zeros((n_paths, n_steps), dtype=np.float64)
        prev = np.zeros(n_paths, dtype=np.float64)
        for k in range(n_steps):
            s_k = S[:, k]
            delta = np.asarray(bs_call_delta(s_k, self.K, tau[k], self.sigma))
            w = self.half_width(s_k, tau[k])
            prev = np.clip(prev, delta - w, delta + w)
            out[:, k] = prev
        return features.new_tensor(out).unsqueeze(-1)


__all__ = ["WhalleyWilmottBandHedge", "bs_call_gamma"]
