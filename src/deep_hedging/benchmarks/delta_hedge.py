"""Model-hedge benchmarks (Heston and Black-Scholes).

Section 5.2 of Buehler et al. (2019): when the market dynamics are perfectly
known and trading is continuous, the option's payoff is replicated by
holding ``delta^1_t = partial_S u(t, S_t, V_t)`` units of spot and
``delta^2_t = partial_v u(t, S_t, V_t) / partial_v L(t, V_t)`` units of
variance swap, where ``u`` is the option's pricing function and ``L`` is the
variance-swap residual (eq. 33).

In discrete time these analytic deltas form the *model hedge* benchmark
``delta^H``; this module computes them on the simulated MC trajectories via
the Fourier formulas in ``heston_fourier``.
"""
from __future__ import annotations

import numpy as np

from deep_hedging.benchmarks.heston_fourier import (
    HestonFourierParams,
    heston_call_delta_spot,
    heston_call_dprice_dvariance,
    heston_call_price,
)
from deep_hedging.markets.heston import HestonParams
from deep_hedging.markets.black_scholes import bs_call_delta, bs_call_price


class HestonModelHedge:
    """Compute the analytic model hedge ``(delta^1_k, delta^2_k)`` for a call.

    The reference is a European call ``Z = (S^1_T - K)^+`` with maturity
    ``T``.  We approximate the analytic deltas by finite differences of the
    Lewis (2001) one-integral Fourier price.
    """

    def __init__(self, params: HestonParams, K: float, T: float):
        self.params = params
        self.K = K
        self.T = T
        self.fparams = HestonFourierParams(
            alpha=params.alpha, b=params.b, sigma=params.sigma, rho=params.rho
        )

    def price(self, t: np.ndarray, S: np.ndarray, V: np.ndarray) -> np.ndarray:
        """Vectorised price ``u(t_k, S_k, V_k)`` on the trajectories."""
        S = np.asarray(S)
        V = np.asarray(V)
        out = np.empty_like(S, dtype=np.float64)
        for k, tk in enumerate(t):
            tau = float(self.T - tk)
            out[..., k] = heston_call_price(
                S[..., k], V[..., k], self.K, tau, self.fparams
            )
        return out

    def deltas(
        self,
        t: np.ndarray,
        S: np.ndarray,
        V: np.ndarray,
        return_dvariance: bool = True,
    ) -> tuple[np.ndarray, np.ndarray] | np.ndarray:
        """Spot delta and (optionally) variance derivative on trajectories."""
        S = np.asarray(S)
        V = np.asarray(V)
        d1 = np.empty_like(S, dtype=np.float64)
        if return_dvariance:
            d2 = np.empty_like(S, dtype=np.float64)
        for k, tk in enumerate(t):
            tau = float(self.T - tk)
            if tau <= 1e-10:
                d1[..., k] = (S[..., k] > self.K).astype(np.float64)
                if return_dvariance:
                    d2[..., k] = 0.0
                continue
            d1[..., k] = heston_call_delta_spot(
                S[..., k], V[..., k], self.K, tau, self.fparams
            )
            if return_dvariance:
                d2[..., k] = heston_call_dprice_dvariance(
                    S[..., k], V[..., k], self.K, tau, self.fparams
                )
        if return_dvariance:
            return d1, d2
        return d1

    def variance_swap_dvariance(self, t: np.ndarray) -> np.ndarray:
        """``partial_v L(t, V)`` along the time grid.

        ``L(t, v) = (v - b)/alpha * (1 - exp(-alpha (T - t))) + b (T - t)``
        so ``partial_v L = (1 - exp(-alpha (T - t))) / alpha``.
        """
        t = np.asarray(t)
        return (1.0 - np.exp(-self.params.alpha * (self.T - t))) / self.params.alpha


class BlackScholesModelHedge:
    """Black-Scholes delta hedge for a European call."""

    def __init__(self, sigma: float, K: float, T: float, r: float = 0.0, q: float = 0.0):
        self.sigma = sigma
        self.K = K
        self.T = T
        self.r = r
        self.q = q

    def price(self, t: np.ndarray, S: np.ndarray) -> np.ndarray:
        tau = self.T - np.asarray(t)
        return bs_call_price(S, self.K, tau, self.sigma, r=self.r, q=self.q)

    def delta(self, t: np.ndarray, S: np.ndarray) -> np.ndarray:
        tau = self.T - np.asarray(t)
        return bs_call_delta(S, self.K, tau, self.sigma, r=self.r, q=self.q)


__all__ = ["HestonModelHedge", "BlackScholesModelHedge"]
