"""GJR-GARCH(1,1) with Student-t innovations.

Following equation (37) of Buehler et al. (2019) used for the S&P500
experiment of Section 5.5:

    log(S_k / S_{k-1}) = mu + eps_k
    eps_k = sigma_k z_k,  z_k iid Student-t(nu)
    sigma_k^2 = omega + alpha * eps_{k-1}^2 + beta * sigma_{k-1}^2 + gamma * eps_{k-1}^2 * 1_{eps_{k-1} < 0}

We wrap the ``arch`` package both for maximum-likelihood fitting and for
forward sampling, with chunked HDF5 caching for 10^6+ paths.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from arch import arch_model


@dataclass
class GJRGarchFit:
    mu: float
    omega: float
    alpha: float
    beta: float
    gamma: float
    nu: float                       # Student-t degrees of freedom
    last_eps: float                 # final residual (epsilon_T)
    last_sigma2: float              # final conditional variance
    s_last: float                   # final observed price
    log_likelihood: float


def fit_gjr_garch(returns: np.ndarray, mean: str = "Constant") -> GJRGarchFit:
    """Maximum-likelihood fit of a GJR-GARCH(1,1) with Student-t innovations."""
    returns = np.asarray(returns, dtype=np.float64).ravel()
    if returns.ndim != 1:
        raise ValueError("returns must be one-dimensional")
    # arch expects percentage returns for numerical stability
    series = pd.Series(returns * 100.0)
    model = arch_model(series, mean=mean, vol="GARCH", p=1, o=1, q=1, dist="t")
    res = model.fit(disp="off")
    p = res.params
    # Pull out parameters; map back to log-return scale
    mu = float(p["mu"]) / 100.0 if "mu" in p else 0.0
    omega = float(p["omega"]) / (100.0**2)
    alpha = float(p["alpha[1]"])
    gamma = float(p["gamma[1]"])
    beta = float(p["beta[1]"])
    nu = float(p["nu"])
    eps_pct = (series - res.params.get("mu", 0.0)).values
    sig2_pct = res.conditional_volatility.values**2
    last_eps = float(eps_pct[-1]) / 100.0
    last_sigma2 = float(sig2_pct[-1]) / (100.0**2)
    return GJRGarchFit(
        mu=mu,
        omega=omega,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        nu=nu,
        last_eps=last_eps,
        last_sigma2=last_sigma2,
        s_last=np.nan,
        log_likelihood=float(res.loglikelihood),
    )


def simulate_gjr_garch(
    fit: GJRGarchFit,
    s0: float,
    n_paths: int,
    n_steps: int,
    seed: int | None = None,
    dtype: np.dtype = np.float32,
) -> dict[str, np.ndarray]:
    """Forward-simulate from a calibrated GJR-GARCH(1,1) Student-t model.

    The initial state ``(eps_0, sigma_0^2)`` is taken from the fit's terminal
    residual and conditional variance (so the simulation starts where the
    observed series ended).
    """
    if n_paths <= 0 or n_steps <= 0:
        raise ValueError("n_paths and n_steps must be positive")
    rng = np.random.default_rng(seed)

    eps_prev = np.full(n_paths, fit.last_eps, dtype=np.float64)
    sigma2_prev = np.full(n_paths, fit.last_sigma2, dtype=np.float64)
    log_s = np.empty((n_paths, n_steps + 1), dtype=np.float64)
    log_s[:, 0] = np.log(s0)

    # Standardised Student-t: var = nu/(nu-2), so divide by sqrt(nu/(nu-2))
    nu = fit.nu
    t_scale = np.sqrt((nu - 2.0) / nu) if nu > 2.0 else 1.0

    for k in range(n_steps):
        sigma2 = (
            fit.omega
            + fit.alpha * eps_prev**2
            + fit.beta * sigma2_prev
            + fit.gamma * eps_prev**2 * (eps_prev < 0.0)
        )
        sigma2 = np.clip(sigma2, a_min=1e-16, a_max=None)
        z = rng.standard_t(nu, size=n_paths) * t_scale
        eps = np.sqrt(sigma2) * z
        log_s[:, k + 1] = log_s[:, k] + fit.mu + eps
        eps_prev = eps
        sigma2_prev = sigma2

    return {
        "S": np.exp(log_s).astype(dtype),
        "t": np.arange(n_steps + 1, dtype=dtype),
    }


def simulate_gjr_garch_chunked(
    fit: GJRGarchFit,
    s0: float,
    n_paths: int,
    n_steps: int,
    cache_path: str | Path,
    chunk_paths: int = 50_000,
    seed: int | None = None,
    dtype: np.dtype = np.float32,
) -> None:
    """Stream a large simulation to disk in HDF5 chunks.

    Reading is done via h5py memory-mapping; this avoids holding the full path
    tensor in RAM when ``n_paths`` is in the millions.
    """
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    with h5py.File(cache_path, "w") as f:
        ds = f.create_dataset(
            "S", shape=(n_paths, n_steps + 1), dtype=dtype, compression="lzf"
        )
        f.create_dataset("t", data=np.arange(n_steps + 1, dtype=dtype))
        for k_attr in ("mu", "omega", "alpha", "beta", "gamma", "nu"):
            f.attrs[k_attr] = getattr(fit, k_attr)
        f.attrs["s0"] = float(s0)
        f.attrs["n_paths"] = int(n_paths)
        f.attrs["n_steps"] = int(n_steps)

        nu = fit.nu
        t_scale = np.sqrt((nu - 2.0) / nu) if nu > 2.0 else 1.0
        offset = 0
        while offset < n_paths:
            m = min(chunk_paths, n_paths - offset)
            eps_prev = np.full(m, fit.last_eps, dtype=np.float64)
            sigma2_prev = np.full(m, fit.last_sigma2, dtype=np.float64)
            log_s = np.empty((m, n_steps + 1), dtype=np.float64)
            log_s[:, 0] = np.log(s0)
            for k in range(n_steps):
                sigma2 = (
                    fit.omega
                    + fit.alpha * eps_prev**2
                    + fit.beta * sigma2_prev
                    + fit.gamma * eps_prev**2 * (eps_prev < 0.0)
                )
                sigma2 = np.clip(sigma2, a_min=1e-16, a_max=None)
                z = rng.standard_t(nu, size=m) * t_scale
                eps = np.sqrt(sigma2) * z
                log_s[:, k + 1] = log_s[:, k] + fit.mu + eps
                eps_prev = eps
                sigma2_prev = sigma2
            ds[offset:offset + m] = np.exp(log_s).astype(dtype)
            offset += m


__all__ = [
    "GJRGarchFit",
    "fit_gjr_garch",
    "simulate_gjr_garch",
    "simulate_gjr_garch_chunked",
]
