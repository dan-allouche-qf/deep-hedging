"""Heston call-option pricer via Fourier inversion.

Uses the so-called "Little Heston Trap" characteristic function of Albrecher
et al. (2007), known to be numerically stable across maturities and strikes:

    phi(u) = E[ exp(i u X_tau) | X_0, V_0 ] = exp(C(u, tau) + D(u, tau) V_0 + i u X_0)

with X_t = log(S_t) and (rate r = 0 for our experiments)

    beta = kappa - rho sigma i u
    d    = sqrt(beta^2 + sigma^2 (i u + u^2))
    g    = (beta - d) / (beta + d)
    D    = (beta - d) / sigma^2 * (1 - exp(-d tau)) / (1 - g exp(-d tau))
    C    = kappa theta / sigma^2 * ( (beta - d) tau
                                    - 2 log( (1 - g exp(-d tau)) / (1 - g) ) )

We use Lewis (2001) single-integral pricing,

    C(S, K, tau) = S - sqrt(S K) / pi
                 * int_0^inf  Re[ exp((1/2 - i u) log(K/S)) phi(u - i/2) ] / (u^2 + 1/4) du,

which is robust and easy to vectorise on a fixed Gauss-Legendre quadrature
grid.  The Heston parameters use the article's notation: ``alpha`` is the
mean-reversion speed, ``b`` is the long-run variance, ``sigma`` is the vol of
vol, ``rho`` the leverage correlation.

The module also exposes finite-difference Greeks ``delta_S`` and ``delta_v``
needed for the model-hedge benchmark of the paper (eq 33).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HestonFourierParams:
    alpha: float
    b: float
    sigma: float
    rho: float


def _heston_cf(
    u: np.ndarray,        # shape (n_u,)
    tau: float,
    V: np.ndarray,        # shape (n_pts,)
    params: HestonFourierParams,
) -> np.ndarray:
    """Heston "Little Trap" characteristic function evaluated on (V) x (u).

    Returns a complex array of shape ``(n_pts, n_u)``.
    """
    # Notation map: kappa <-> alpha (mean-reversion speed), theta <-> b
    # (long-run variance). The Heston / Albrecher literature uses (kappa, theta);
    # Buehler et al. 2019 use (alpha, b). They refer to the same quantities.
    kappa = params.alpha
    theta = params.b
    sigma = params.sigma
    rho = params.rho

    iu = 1j * u
    beta = kappa - rho * sigma * iu
    d = np.sqrt(beta**2 + sigma**2 * (iu + u**2))
    g = (beta - d) / (beta + d)
    exp_neg_d_tau = np.exp(-d * tau)
    one_minus_g_exp = 1.0 - g * exp_neg_d_tau

    D = (beta - d) / sigma**2 * (1.0 - exp_neg_d_tau) / one_minus_g_exp
    C = (
        kappa * theta / sigma**2
        * ((beta - d) * tau - 2.0 * np.log(one_minus_g_exp / (1.0 - g)))
    )
    # Broadcast V (n_pts,) against u-dependent terms (n_u,):
    return np.exp(C[None, :] + D[None, :] * V[:, None])


def heston_call_price(
    S: np.ndarray,
    V: np.ndarray,
    K: float,
    tau: float,
    params: HestonFourierParams,
    n_quad: int = 256,
    u_max: float = 400.0,
) -> np.ndarray:
    """Vectorised Heston call price via Lewis (2001) one-integral formula.

    ``S`` and ``V`` are broadcast to a common shape; the returned array has
    that broadcast shape.  ``tau`` and ``K`` are scalars (one slice at a
    time); call once per ``(t_k, K)``.
    """
    S = np.asarray(S, dtype=np.float64)
    V = np.asarray(V, dtype=np.float64)
    if tau <= 1e-10:
        return np.maximum(S - K, 0.0)
    if tau < 0:
        raise ValueError("tau must be >= 0")

    flat_S = S.ravel()
    flat_V = V.ravel()
    if flat_S.shape != flat_V.shape:
        flat_S, flat_V = np.broadcast_arrays(flat_S, flat_V)
        flat_S = flat_S.copy().ravel()
        flat_V = flat_V.copy().ravel()

    # Gauss-Legendre nodes on [0, u_max]:
    nodes, weights = np.polynomial.legendre.leggauss(n_quad)
    u = 0.5 * (nodes + 1.0) * u_max
    w_q = 0.5 * weights * u_max

    cf_shift = _heston_cf(u - 0.5j, tau, flat_V, params)   # (n_pts, n_u)
    log_KS = np.log(K) - np.log(flat_S)                     # (n_pts,)
    phase = np.exp((0.5 - 1j * u)[None, :] * log_KS[:, None])
    integrand = np.real(phase * cf_shift) / (u**2 + 0.25)[None, :]
    integral = (integrand * w_q[None, :]).sum(axis=-1)
    sqrt_sk = np.sqrt(flat_S * K)
    call = flat_S - sqrt_sk / math.pi * integral
    return call.reshape(np.broadcast(S, V).shape)


def heston_call_delta_spot(
    S: np.ndarray,
    V: np.ndarray,
    K: float,
    tau: float,
    params: HestonFourierParams,
    bump: float = 1e-2,
    **fourier_kwargs,
) -> np.ndarray:
    """Spot delta ``∂C/∂S`` by central finite difference."""
    plus = heston_call_price(S * (1.0 + bump), V, K, tau, params, **fourier_kwargs)
    minus = heston_call_price(S * (1.0 - bump), V, K, tau, params, **fourier_kwargs)
    return (plus - minus) / (2.0 * S * bump)


def heston_call_dprice_dvariance(
    S: np.ndarray,
    V: np.ndarray,
    K: float,
    tau: float,
    params: HestonFourierParams,
    bump: float = 1e-4,
    **fourier_kwargs,
) -> np.ndarray:
    """``∂C/∂V`` by central finite difference."""
    V_plus = np.maximum(V + bump, 1e-8)
    V_minus = np.maximum(V - bump, 1e-8)
    plus = heston_call_price(S, V_plus, K, tau, params, **fourier_kwargs)
    minus = heston_call_price(S, V_minus, K, tau, params, **fourier_kwargs)
    return (plus - minus) / (V_plus - V_minus)


__all__ = [
    "HestonFourierParams",
    "heston_call_price",
    "heston_call_delta_spot",
    "heston_call_dprice_dvariance",
]
