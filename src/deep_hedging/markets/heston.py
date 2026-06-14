"""Heston stochastic volatility simulator.

Variance is sampled exactly from the CIR transition law via the Poisson-mixture
representation of the non-central chi-square distribution (Glasserman 2004,
Section 3.4), which is robust when the Feller condition is violated.

Log-spot is propagated using the simplified Broadie-Kaya / Andersen (2008)
scheme that conditions on the sampled variance increment, exploiting the
integration-by-parts identity for the cross-term rho * int sqrt(V) dW.

Eq. (29) of Buehler et al. (2019):

    dS = sqrt(V) S dB
    dV = alpha (b - V) dt + sigma sqrt(V) dW
    Corr(dB, dW) = rho dt

with the article's parameters s0=100, v0=0.04, alpha=1, b=0.04, sigma=2,
rho=-0.7, T=30/365.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from pathlib import Path

import h5py
import numpy as np


@dataclass(frozen=True)
class HestonParams:
    """Parameters of the Heston SDE under a martingale measure (zero rates)."""

    s0: float = 100.0
    v0: float = 0.04
    alpha: float = 1.0
    b: float = 0.04
    sigma: float = 2.0
    rho: float = -0.7

    def __post_init__(self) -> None:
        if not -1.0 <= self.rho <= 1.0:
            raise ValueError("rho must lie in [-1, 1]")
        for name, value in [
            ("s0", self.s0),
            ("alpha", self.alpha),
            ("b", self.b),
            ("sigma", self.sigma),
        ]:
            if value <= 0:
                raise ValueError(f"{name} must be > 0")
        if self.v0 < 0:
            raise ValueError("v0 must be >= 0")

    @property
    def feller_lhs(self) -> float:
        return 2.0 * self.alpha * self.b

    @property
    def feller_rhs(self) -> float:
        return self.sigma**2

    @property
    def feller_satisfied(self) -> bool:
        return self.feller_lhs >= self.feller_rhs


def _sample_cir_transition(
    v_prev: np.ndarray,
    alpha: float,
    b: float,
    sigma: float,
    dt: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """One step of exact CIR sampling.

    V_{t+dt} given V_t is distributed as c * X, where
        c = sigma^2 (1 - exp(-alpha dt)) / (4 alpha),
        X ~ noncentral chi-square with degrees of freedom d = 4 alpha b / sigma^2
        and non-centrality lambda = V_t exp(-alpha dt) / c.

    For d < 1 (Feller violated) we sample via the Poisson-Gamma mixture
        N ~ Poisson(lambda / 2),  X | N ~ Gamma(d/2 + N, scale=2),
    which is numerically stable even when V_t is very small.
    """
    exp_dt = math.exp(-alpha * dt)
    c = sigma**2 * (1.0 - exp_dt) / (4.0 * alpha)
    d = 4.0 * alpha * b / sigma**2

    lam = v_prev * exp_dt / c

    if d >= 1.0:
        x = rng.noncentral_chisquare(d, lam)
    else:
        n_pois = rng.poisson(lam / 2.0)
        shape = d / 2.0 + n_pois
        x = rng.gamma(shape, scale=2.0)
    return c * x


def _qe_log_spot_step(
    log_s_prev: np.ndarray,
    v_prev: np.ndarray,
    v_next: np.ndarray,
    alpha: float,
    b: float,
    sigma: float,
    rho: float,
    dt: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Andersen (2008) log-spot step conditioned on (V_t, V_{t+dt}).

    Uses the trapezoidal weights gamma_1 = gamma_2 = 1/2.  Derived from the
    identity int_t^{t+dt} sqrt(V) dW = (V_{t+dt} - V_t - alpha b dt
    + alpha * int_t^{t+dt} V ds) / sigma applied inside the log-spot SDE.
    """
    gamma1 = 0.5
    gamma2 = 0.5

    rho_over_sigma = rho / sigma
    k0 = -rho_over_sigma * alpha * b * dt
    k1 = gamma1 * dt * (alpha * rho_over_sigma - 0.5) - rho_over_sigma
    k2 = gamma2 * dt * (alpha * rho_over_sigma - 0.5) + rho_over_sigma
    k3 = gamma1 * dt * (1.0 - rho * rho)
    k4 = gamma2 * dt * (1.0 - rho * rho)

    var = np.clip(k3 * v_prev + k4 * v_next, a_min=0.0, a_max=None)
    z = rng.standard_normal(size=log_s_prev.shape)
    return log_s_prev + k0 + k1 * v_prev + k2 * v_next + np.sqrt(var) * z


class HestonSimulator:
    """Exact-variance / conditional-log-spot Heston simulator."""

    def __init__(self, params: HestonParams):
        self.params = params

    def simulate(
        self,
        n_paths: int,
        n_steps: int,
        T: float,
        seed: int | None = None,
        dtype: np.dtype = np.float32,
        return_integrated_variance: bool = True,
    ) -> dict[str, np.ndarray]:
        """Generate ``n_paths`` Heston trajectories.

        Returns a dict with keys
            ``t``  : (n_steps + 1,) grid in [0, T]
            ``S``  : (n_paths, n_steps + 1) spot
            ``V``  : (n_paths, n_steps + 1) variance
            ``IV`` : (n_paths, n_steps + 1) trapezoidal int_0^t V ds  [optional]
        """
        if n_paths <= 0 or n_steps <= 0 or T <= 0:
            raise ValueError("n_paths, n_steps and T must be positive")

        p = self.params
        rng = np.random.default_rng(seed)
        dt = T / n_steps

        t_grid = np.linspace(0.0, T, n_steps + 1, dtype=np.float64)

        v = np.empty((n_paths, n_steps + 1), dtype=np.float64)
        log_s = np.empty_like(v)
        v[:, 0] = p.v0
        log_s[:, 0] = math.log(p.s0)

        if return_integrated_variance:
            iv = np.zeros_like(v)

        for k in range(n_steps):
            v_next = _sample_cir_transition(
                v[:, k], p.alpha, p.b, p.sigma, dt, rng
            )
            log_s[:, k + 1] = _qe_log_spot_step(
                log_s[:, k],
                v[:, k],
                v_next,
                p.alpha,
                p.b,
                p.sigma,
                p.rho,
                dt,
                rng,
            )
            v[:, k + 1] = v_next
            if return_integrated_variance:
                iv[:, k + 1] = iv[:, k] + 0.5 * dt * (v[:, k] + v_next)

        s = np.exp(log_s)

        out: dict[str, np.ndarray] = {
            "t": t_grid.astype(dtype),
            "S": s.astype(dtype),
            "V": v.astype(dtype),
        }
        if return_integrated_variance:
            out["IV"] = iv.astype(dtype)
        return out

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
        """Simulate (or reload) and cache trajectories under HDF5.

        The cache key encodes the parameters, grid, sample size and seed; a
        mismatch triggers regeneration unless ``overwrite=False`` and the file
        already matches the expected signature.
        """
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
                        return {
                            "t": f["t"][...],
                            "S": f["S"][...],
                            "V": f["V"][...],
                            **({"IV": f["IV"][...]} if "IV" in f else {}),
                        }
            except (OSError, KeyError):
                pass

        data = self.simulate(n_paths, n_steps, T, seed=seed, dtype=dtype)
        with h5py.File(cache_path, "w") as f:
            for k, v in sig.items():
                f.attrs[k] = v
            for name, arr in data.items():
                f.create_dataset(name, data=arr, compression="lzf")
        return data


__all__ = ["HestonParams", "HestonSimulator"]
