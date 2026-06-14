"""Black-Scholes log-normal simulator and analytic helpers.

Used in Section 5.3 of Buehler et al. (2019) as the one-dimensional benchmark
for the O(epsilon^{2/3}) price-asymptotics under proportional transaction cost.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from pathlib import Path

import h5py
import numpy as np
from scipy.stats import norm


@dataclass(frozen=True)
class BlackScholesParams:
    s0: float = 100.0
    sigma: float = 0.2
    r: float = 0.0
    q: float = 0.0


class BlackScholesSimulator:
    """Exact log-normal sampler for the Black-Scholes model."""

    def __init__(self, params: BlackScholesParams):
        self.params = params

    def simulate(
        self,
        n_paths: int,
        n_steps: int,
        T: float,
        seed: int | None = None,
        dtype: np.dtype = np.float32,
    ) -> dict[str, np.ndarray]:
        if n_paths <= 0 or n_steps <= 0 or T <= 0:
            raise ValueError("n_paths, n_steps and T must be positive")
        rng = np.random.default_rng(seed)
        dt = T / n_steps
        t_grid = np.linspace(0.0, T, n_steps + 1, dtype=np.float64)

        p = self.params
        drift = (p.r - p.q - 0.5 * p.sigma**2) * dt
        diff = p.sigma * math.sqrt(dt)

        z = rng.standard_normal(size=(n_paths, n_steps))
        log_returns = drift + diff * z
        log_s = np.concatenate(
            [np.full((n_paths, 1), math.log(p.s0)), log_returns], axis=1
        ).cumsum(axis=1)
        s = np.exp(log_s)
        return {"t": t_grid.astype(dtype), "S": s.astype(dtype)}

    def simulate_cached(
        self,
        cache_path: str | Path,
        n_paths: int,
        n_steps: int,
        T: float,
        seed: int | None = None,
        dtype: np.dtype = np.float32,
        overwrite: bool = False,
    ) -> dict[str, np.ndarray]:
        cache_path = Path(cache_path)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        sig = {
            **asdict(self.params),
            "n_paths": n_paths,
            "n_steps": n_steps,
            "T": T,
            "seed": -1 if seed is None else int(seed),
            "dtype": np.dtype(dtype).str,
        }
        if cache_path.exists() and not overwrite:
            try:
                with h5py.File(cache_path, "r") as f:
                    stored = {k: f.attrs[k] for k in sig.keys() if k in f.attrs}
                    if stored == sig:
                        return {"t": f["t"][...], "S": f["S"][...]}
            except (OSError, KeyError):
                pass
        data = self.simulate(n_paths, n_steps, T, seed=seed, dtype=dtype)
        with h5py.File(cache_path, "w") as f:
            for k, v in sig.items():
                f.attrs[k] = v
            for name, arr in data.items():
                f.create_dataset(name, data=arr, compression="lzf")
        return data


def bs_call_price(
    S: np.ndarray | float,
    K: float,
    tau: np.ndarray | float,
    sigma: float,
    r: float = 0.0,
    q: float = 0.0,
) -> np.ndarray | float:
    """European call price under Black-Scholes."""
    S = np.asarray(S, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    # Numerical floor for time-to-maturity: at tau < eps we return the
    # intrinsic value below. Matches `heston_call_price` for consistency.
    eps = 1e-10
    tau_safe = np.where(tau > eps, tau, eps)
    vol = sigma * np.sqrt(tau_safe)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * tau_safe) / vol
    d2 = d1 - vol
    call = S * np.exp(-q * tau_safe) * norm.cdf(d1) - K * np.exp(-r * tau_safe) * norm.cdf(d2)
    payoff_terminal = np.maximum(S - K, 0.0)
    return np.where(tau > eps, call, payoff_terminal)


def bs_call_delta(
    S: np.ndarray | float,
    K: float,
    tau: np.ndarray | float,
    sigma: float,
    r: float = 0.0,
    q: float = 0.0,
) -> np.ndarray | float:
    """Black-Scholes call delta."""
    S = np.asarray(S, dtype=np.float64)
    tau = np.asarray(tau, dtype=np.float64)
    # Numerical floor for time-to-maturity: at tau < eps we return the
    # intrinsic value below. Matches `heston_call_price` for consistency.
    eps = 1e-10
    tau_safe = np.where(tau > eps, tau, eps)
    vol = sigma * np.sqrt(tau_safe)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * tau_safe) / vol
    delta = np.exp(-q * tau_safe) * norm.cdf(d1)
    terminal_delta = (S > K).astype(np.float64)
    return np.where(tau > eps, delta, terminal_delta)


__all__ = [
    "BlackScholesParams",
    "BlackScholesSimulator",
    "bs_call_price",
    "bs_call_delta",
]
