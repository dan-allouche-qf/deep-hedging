"""Multi-seed run of Section 5.5 (S&P500, T_days = 240) at article scale.

Reruns the bi-weekly-rebalanced deep hedge against the daily-recalibrated
Black-Scholes hedge for the long-horizon T=240 case, with five seeds and
HDF5-streaming training so the article's $N = 2 \cdot 10^7$ training-set
fits in 16 GB of RAM.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from deep_hedging.benchmarks import practitioner_bs_hedge, realized_vol_filter
from deep_hedging.costs import NoCost
from deep_hedging.markets import (
    bs_call_price,
    fit_gjr_garch,
    simulate_gjr_garch,
    simulate_gjr_garch_chunked,
)
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import MeanVariance
from deep_hedging.training import Evaluator

from _common import PATHS, TABLES, ensure_dirs, to_tensor
from streaming import train_streaming

MODELS = Path(__file__).resolve().parents[1] / "results" / "models"


DATA = Path(__file__).resolve().parents[1] / "data" / "sp500"
SYMBOL = "^GSPC"
T_DAYS = 240
REBAL_EVERY = 10
N_TRAIN = 5_000_000   # article-scale push per seed (5*10^6; main run uses 2*10^7)
N_TEST = 200_000
EPOCHS = 40           # bumped with optimised streaming
BATCH = 2048
LR = 1e-4
CHUNK_PATHS = 50_000
SEEDS = [1, 7, 42, 101, 2026]


def load_returns() -> np.ndarray:
    cache = DATA / "GSPC_close.parquet"
    closes = pd.read_parquet(cache)["close"]
    return np.log(closes / closes.shift(1)).dropna().values


def one_seed(log_returns: np.ndarray, seed: int) -> dict:
    train_returns = log_returns[:-T_DAYS]
    fit = fit_gjr_garch(train_returns)
    sigma_bs = float(train_returns.std() * np.sqrt(252.0))
    n_rebal = max(1, T_DAYS // REBAL_EVERY)
    times = np.linspace(0.0, T_DAYS / 252.0, n_rebal + 1, dtype=np.float64)
    T = float(times[-1])
    K = 1.0
    q_bs = float(bs_call_price(1.0, K, T, sigma_bs))
    keep_idx = np.arange(0, T_DAYS + 1, REBAL_EVERY, dtype=np.int64)

    # Train paths to HDF5
    train_h5 = PATHS / f"sp500_T{T_DAYS}_N{N_TRAIN}_seed{seed}_ms.h5"
    if not train_h5.exists():
        simulate_gjr_garch_chunked(
            fit, s0=1.0, n_paths=N_TRAIN, n_steps=T_DAYS,
            cache_path=train_h5, chunk_paths=CHUNK_PATHS, seed=seed,
        )

    torch.manual_seed(seed)
    strat = HedgingStrategy(
        n_steps=n_rebal, feature_dim=2, d=1,
        hidden_dims=(40, 40), variant="simpler", normalisation="batch",
    )
    garch_params = dict(
        omega=fit.omega, alpha=fit.alpha, beta=fit.beta, gamma=fit.gamma,
        mu=fit.mu, sigma2_0=fit.last_sigma2,
    )
    ckpt_dir = MODELS / f"sp500_ms_T{T_DAYS}_seed{seed}_ckpt"
    train_streaming(
        strategy=strat, risk_measure=MeanVariance(), cost_fn=NoCost(),
        h5_path=train_h5, keep_idx=keep_idx, K=K, p0=q_bs,
        n_epochs=EPOCHS, batch_size=BATCH, lr=LR, device="cpu",
        seed=seed, log_every=5,
        save_every=5, checkpoint_dir=ckpt_dir,
        garch_params=garch_params, grad_clip=1.0,
    )

    # Test paths in memory
    test_sim = simulate_gjr_garch(fit, s0=1.0, n_paths=N_TEST, n_steps=T_DAYS, seed=seed + 11)
    test_S_full = test_sim["S"]
    test_S = test_S_full[:, keep_idx]
    test_lr = np.diff(np.log(test_S_full), axis=1)
    test_sigma2 = realized_vol_filter(
        test_lr,
        omega=fit.omega, alpha=fit.alpha, beta=fit.beta, gamma=fit.gamma,
        mu=fit.mu, sigma2_0=fit.last_sigma2,
    )
    test_sigma_ann = np.sqrt(test_sigma2 * 252.0)[:, keep_idx]
    feat_te = np.stack(
        [np.log(test_S[:, :-1]), np.log(test_sigma_ann[:, :-1])], axis=-1,
    )
    price_te = test_S[..., None]
    payoff_te = np.maximum(test_S[:, -1] - K, 0.0)

    evaluator = Evaluator(device="cpu")
    rep = evaluator.evaluate(
        strat, to_tensor(feat_te), to_tensor(price_te), to_tensor(payoff_te),
        NoCost(), risk_measure=MeanVariance(), p0=q_bs,
    )
    deep_mse = rep.summary["mse"]

    # BS practitioner baseline
    test_returns_sim = np.diff(np.log(test_sim["S"]), axis=1)
    sigma_path = np.sqrt(
        realized_vol_filter(
            test_returns_sim,
            omega=fit.omega, alpha=fit.alpha, beta=fit.beta, gamma=fit.gamma,
            mu=fit.mu, sigma2_0=fit.last_sigma2,
        )
    ) * np.sqrt(252.0)
    sigma_path = sigma_path[:, keep_idx]
    bs_holdings = practitioner_bs_hedge(
        S=test_sim["S"][:, keep_idx], sigma=sigma_path,
        K=K, times_in_years=times, T=T,
    )
    diffs = test_sim["S"][:, keep_idx][:, 1:] - test_sim["S"][:, keep_idx][:, :-1]
    bs_gains = (bs_holdings * diffs).sum(axis=-1)
    bs_pnl = -payoff_te + q_bs + bs_gains
    bs_mse = float((bs_pnl ** 2).mean())

    return {
        "seed": seed,
        "deep_mse": deep_mse,
        "bs_mse": bs_mse,
        "deep_beats_bs": bool(deep_mse < bs_mse),
        "q_bs": q_bs,
        "sigma_bs": sigma_bs,
    }


def run() -> dict:
    ensure_dirs()
    print(f"5.5 multi-seed (T=240): {len(SEEDS)} seeds, N_train={N_TRAIN:,}")
    log_returns = load_returns()
    print(f"  loaded {len(log_returns)} log-returns from cache")

    runs = []
    for s in SEEDS:
        print(f"\n[seed {s}]")
        r = one_seed(log_returns, s)
        runs.append(r)
        print(f"  deep_mse={r['deep_mse']:.6f}, bs_mse={r['bs_mse']:.6f}, deep<bs? {r['deep_beats_bs']}")

    deep = np.array([r["deep_mse"] for r in runs])
    bs = np.array([r["bs_mse"] for r in runs])
    summary = {
        "section": "5.5 multi-seed (T=240, article-scale)",
        "n_train": N_TRAIN, "epochs": EPOCHS,
        "seeds": SEEDS,
        "runs": runs,
        "deep_mse_mean": float(deep.mean()),
        "deep_mse_std": float(deep.std(ddof=1)),
        "bs_mse_mean": float(bs.mean()),
        "bs_mse_std": float(bs.std(ddof=1)),
        "deep_beats_bs_count": int(sum(r["deep_beats_bs"] for r in runs)),
    }
    (TABLES / "exp_5_5_multiseed.json").write_text(json.dumps(summary, indent=2))
    print(f"\ndeep_mse = {summary['deep_mse_mean']:.6f} ± {summary['deep_mse_std']:.6f}")
    print(f"bs_mse   = {summary['bs_mse_mean']:.6f} ± {summary['bs_mse_std']:.6f}")
    print(f"deep<bs in {summary['deep_beats_bs_count']}/{len(SEEDS)} seeds")
    return summary


if __name__ == "__main__":
    run()
