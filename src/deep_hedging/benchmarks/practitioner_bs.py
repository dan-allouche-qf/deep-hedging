"""Daily-recalibrated Black-Scholes hedging strategy.

Section 5.5 of Buehler et al. (2019): on real S&P500 data the comparison
strategy is a *practitioner's* Black-Scholes hedge,

    delta^H_k = Phi(d_1(S_k, K, T - t_k, sigma_k))

where ``sigma_k`` is the implied volatility plugged into the BS formula at
trade time.  Following the article, we use the realized-volatility filter
induced by the calibrated GJR-GARCH(1,1) model (i.e. ``sigma_k`` is the
square root of the conditional variance ``sigma_k^2`` produced by the GARCH
recursion on the path).
"""
from __future__ import annotations

import numpy as np

from deep_hedging.markets.black_scholes import bs_call_delta


def realized_vol_filter(
    log_returns: np.ndarray,
    omega: float,
    alpha: float,
    beta: float,
    gamma: float,
    mu: float,
    sigma2_0: float,
) -> np.ndarray:
    """Run the GJR-GARCH conditional-variance recursion forward.

    Returns the (n_paths, n_steps + 1) array of ``sigma_k^2`` values.
    """
    eps = log_returns - mu
    sigma2 = np.empty_like(eps, shape=(eps.shape[0], eps.shape[1] + 1), dtype=np.float64)
    sigma2[:, 0] = sigma2_0
    for k in range(eps.shape[1]):
        sigma2[:, k + 1] = (
            omega
            + alpha * eps[:, k]**2
            + beta * sigma2[:, k]
            + gamma * eps[:, k]**2 * (eps[:, k] < 0.0)
        )
    return np.clip(sigma2, a_min=1e-16, a_max=None)


def practitioner_bs_hedge(
    S: np.ndarray,
    sigma: np.ndarray,
    K: float,
    times_in_years: np.ndarray,
    T: float,
    r: float = 0.0,
    q: float = 0.0,
) -> np.ndarray:
    """Compute the daily-recalibrated BS delta on each path / time step.

    ``S``: (n_paths, n_steps + 1) spot.
    ``sigma``: (n_paths, n_steps + 1) per-step implied volatility (annualised).
    ``times_in_years``: (n_steps + 1,) trading dates in years.
    Returns the (n_paths, n_steps) holdings.
    """
    n_steps = S.shape[1] - 1
    holdings = np.empty((S.shape[0], n_steps), dtype=np.float64)
    for k in range(n_steps):
        tau = T - float(times_in_years[k])
        holdings[:, k] = bs_call_delta(
            S[:, k], K, tau, sigma[:, k], r=r, q=q
        )
    return holdings


__all__ = ["realized_vol_filter", "practitioner_bs_hedge"]
