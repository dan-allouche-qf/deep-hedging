"""Shared utilities for the deep-hedging experiments."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, is_dataclass
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch

from deep_hedging.markets import (
    HestonParams,
    HestonSimulator,
    variance_swap_price,
)


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
TABLES = RESULTS / "tables"
PATHS = RESULTS / "paths"
MODELS = RESULTS / "models"


def ensure_dirs() -> None:
    for p in (RESULTS, FIGS, TABLES, PATHS, MODELS):
        p.mkdir(parents=True, exist_ok=True)


def save_table(path: Path, table: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serialisable: dict = {}
    for k, v in table.items():
        if is_dataclass(v):
            serialisable[k] = asdict(v)
        elif isinstance(v, (np.ndarray,)):
            serialisable[k] = v.tolist()
        elif isinstance(v, torch.Tensor):
            serialisable[k] = v.detach().cpu().tolist()
        else:
            serialisable[k] = v
    with open(path, "w") as f:
        json.dump(serialisable, f, indent=2)


def to_tensor(x: np.ndarray, dtype=torch.float32) -> torch.Tensor:
    return torch.from_numpy(np.asarray(x)).to(dtype)


def simulate_heston_with_var_swap(
    params: HestonParams,
    n_paths: int,
    n_steps: int,
    T: float,
    seed: int,
    cache_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, np.ndarray]:
    """Return ``S^1``, ``S^2`` (variance swap), variance, integrated variance and time grid."""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache = cache_dir / f"heston_n{n_paths}_steps{n_steps}_seed{seed}.h5"
        out = HestonSimulator(params).simulate_cached(
            cache_path=cache,
            n_paths=n_paths,
            n_steps=n_steps,
            T=T,
            seed=seed,
            overwrite=overwrite,
        )
    else:
        out = HestonSimulator(params).simulate(n_paths, n_steps, T, seed=seed)
    S2 = variance_swap_price(out["t"], out["V"], out["IV"], T, params.alpha, params.b)
    return {
        "t": out["t"],
        "S1": out["S"],
        "V": out["V"],
        "IV": out["IV"],
        "S2": S2,
    }


def setup_call_features_and_prices(
    sim: dict[str, np.ndarray],
    K: float,
    *,
    feature_kind: str = "logS_V",
    include_var_swap: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (features, prices, payoff) for a European call on ``S^1``.

    * features : (N, n, feature_dim) - inputs to the network at each step k=0..n-1
    * prices  : (N, n+1, d)          - mid-prices of the hedging instruments
    * payoff  : (N,)                  - terminal liability Z = (S^1_T - K)^+
    """
    S1 = sim["S1"]
    V = sim["V"]
    S2 = sim["S2"]

    if feature_kind == "logS_V":
        feats = np.stack([np.log(S1[:, :-1]), V[:, :-1]], axis=-1)
    elif feature_kind == "logS":
        feats = np.log(S1[:, :-1])[..., None]
    else:
        raise ValueError(f"Unknown feature_kind '{feature_kind}'")

    if include_var_swap:
        prices = np.stack([S1, S2], axis=-1)
    else:
        prices = S1[..., None]
    payoff = np.maximum(S1[:, -1] - K, 0.0)
    return feats, prices, payoff


def setup_call_features_and_prices_call_spread(
    sim: dict[str, np.ndarray],
    K1: float,
    K2: float,
    *,
    feature_kind: str = "logS_V",
    include_var_swap: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    S1 = sim["S1"]
    S2 = sim["S2"]
    V = sim["V"]
    if feature_kind == "logS_V":
        feats = np.stack([np.log(S1[:, :-1]), V[:, :-1]], axis=-1)
    elif feature_kind == "logS":
        feats = np.log(S1[:, :-1])[..., None]
    if include_var_swap:
        prices = np.stack([S1, S2], axis=-1)
    else:
        prices = S1[..., None]
    payoff = (np.maximum(S1[:, -1] - K1, 0.0) - np.maximum(S1[:, -1] - K2, 0.0)) / (
        K2 - K1
    )
    return feats, prices, payoff


def plot_hedging_error_histogram(
    pnls: dict[str, np.ndarray],
    title: str,
    out_path: Path,
    bins: int = 80,
    xlim: tuple[float, float] | None = None,
    annotate: dict[str, str] | None = None,
) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for label, x in pnls.items():
        ax.hist(np.asarray(x), bins=bins, alpha=0.55, label=label)
    if xlim is not None:
        ax.set_xlim(*xlim)
    ax.axvline(0.0, color="grey", linewidth=0.5, alpha=0.5)
    ax.set_xlabel(r"terminal hedging error $-Z + p_0 + (\delta\cdot S)_T - C_T(\delta)$")
    ax.set_ylabel("count")
    ax.set_title(title)
    ax.legend()
    if annotate:
        text = "\n".join(f"{k}: {v}" for k, v in annotate.items())
        ax.text(
            0.02,
            0.98,
            text,
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8,
            family="monospace",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
        )
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


class StopWatch:
    def __init__(self, label: str = "task"):
        self.label = label

    def __enter__(self):
        self._t = time.time()
        print(f"[{self.label}] starting ...")
        return self

    def __exit__(self, *exc):
        dt = time.time() - self._t
        print(f"[{self.label}] done in {dt:.1f}s")


__all__ = [
    "ROOT",
    "RESULTS",
    "FIGS",
    "TABLES",
    "PATHS",
    "MODELS",
    "ensure_dirs",
    "save_table",
    "to_tensor",
    "simulate_heston_with_var_swap",
    "setup_call_features_and_prices",
    "setup_call_features_and_prices_call_spread",
    "plot_hedging_error_histogram",
    "StopWatch",
]
