"""Variance-swap price process under the Heston model.

Following equations (30) and (31) of Buehler et al. (2019):

    S2_t := E_Q[ int_0^T V_s ds | F_t ] = int_0^t V_s ds + L(t, V_t)
    L(t, v) = (v - b) / alpha * (1 - exp(-alpha (T - t))) + b * (T - t)

The variance swap is a liquid hedging instrument in the article's experiments,
in addition to the equity S^1.  Its price S^2 is itself an F-adapted process
whose dynamics are needed to feed the network and to compute transaction
costs.
"""
from __future__ import annotations

import numpy as np


def variance_swap_residual(
    t: np.ndarray,
    v: np.ndarray,
    T: float,
    alpha: float,
    b: float,
) -> np.ndarray:
    """Residual term ``L(t, V_t)`` in the variance swap price.

    Vectorises over the leading axes of ``v``.  ``t`` is broadcast against
    ``v`` on the trailing axis.
    """
    if alpha <= 0:
        raise ValueError("alpha (mean-reversion speed) must be > 0")
    tau = T - np.asarray(t, dtype=np.float64)
    if (tau < -1e-12).any():
        raise ValueError("t must be <= T (variance swap is forward-looking)")
    tau = np.clip(tau, a_min=0.0, a_max=None)
    return (np.asarray(v, dtype=np.float64) - b) / alpha * (
        1.0 - np.exp(-alpha * tau)
    ) + b * tau


def variance_swap_price(
    t: np.ndarray,
    v: np.ndarray,
    integrated_variance: np.ndarray,
    T: float,
    alpha: float,
    b: float,
) -> np.ndarray:
    """Price process ``S^2_t`` of a variance swap with maturity ``T``.

    Parameters
    ----------
    t : (n_steps + 1,) time grid
    v : (n_paths, n_steps + 1) instantaneous variance trajectories
    integrated_variance : (n_paths, n_steps + 1) trajectories of
        ``int_0^t V_s ds`` (e.g. trapezoidal approximation)
    """
    t = np.asarray(t)
    iv = np.asarray(integrated_variance, dtype=np.float64)
    residual = variance_swap_residual(t, v, T, alpha, b)
    return (iv + residual).astype(v.dtype, copy=False)


__all__ = ["variance_swap_residual", "variance_swap_price"]
