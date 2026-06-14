"""Experiment 5.5 — Hedging a call on the S&P500 index, ARTICLE-SCALE.

Reproduces Figures 12 and 13 of Buehler, Gonon, Teichmann & Wood (2019)
at the article's training-set size, $N = 2 \cdot 10^7$.

Memory-tight implementation: paths are simulated chunk-by-chunk to an
HDF5 cache via :func:`simulate_gjr_garch_chunked` and read back in
mini-batches during training via :func:`experiments.streaming.train_streaming`.
The peak resident set stays under 4 GB on a 16 GB Apple-Silicon laptop.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yfinance as yf

from deep_hedging.benchmarks import practitioner_bs_hedge, realized_vol_filter
from deep_hedging.costs import NoCost
from deep_hedging.markets import (
    GJRGarchFit,
    bs_call_price,
    fit_gjr_garch,
    simulate_gjr_garch,
    simulate_gjr_garch_chunked,
)
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import CVaR, MeanVariance
from deep_hedging.training import Evaluator

from _common import (
    ensure_dirs,
    FIGS,
    PATHS,
    TABLES,
    plot_hedging_error_histogram,
    save_table,
    StopWatch,
    to_tensor,
)
from streaming import train_streaming, eval_streaming

MODELS = Path(__file__).resolve().parents[1] / "results" / "models"


DATA = Path(__file__).resolve().parents[1] / "data" / "sp500"


SYMBOL = "^GSPC"
START = "2013-03-05"
END = "2018-01-02"
N_TRAIN = 20_000_000   # article-scale N = 2e7 (Buehler et al. 2019, p.1289)
N_TEST = 200_000       # test set stays in memory
EPOCHS = 40            # bumped from 30 with optimised streaming budget allowing
BATCH = 2048           # 2x batch for 1.6x throughput, MSE objective tolerates
LR = 1e-4
DEVICE = "cpu"
CHUNK_PATHS = 50_000   # write-side chunk for HDF5 simulation


def download_sp500() -> pd.Series:
    DATA.mkdir(parents=True, exist_ok=True)
    cache = DATA / f"{SYMBOL[1:]}_close.parquet"
    if cache.exists():
        df = pd.read_parquet(cache)
        return df["close"]
    df = yf.download(SYMBOL, start=START, end=END, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    closes = df["Close"].rename("close")
    closes.to_frame().to_parquet(cache)
    return closes


def realized_vol_train(returns: np.ndarray) -> float:
    return float(returns.std() * np.sqrt(252.0))


def train_window(
    T_days: int,
    log_returns: np.ndarray,
    seed: int,
    risk_measure: torch.nn.Module,
    rebal_every: int = 1,
) -> dict:
    """Train (streaming HDF5) + evaluate the deep hedge on one S&P500 window."""
    assert T_days % rebal_every == 0, (
        f"rebal_every={rebal_every} must divide T_days={T_days} so that "
        "keep_idx and times_in_years align on the same rebalancing dates"
    )
    train_returns = log_returns[:-T_days]
    fit = fit_gjr_garch(train_returns)
    sigma_bs = realized_vol_train(train_returns)

    n_rebal = max(1, T_days // rebal_every)
    times_in_years = np.linspace(0.0, T_days / 252.0, n_rebal + 1, dtype=np.float64)
    T = float(times_in_years[-1])
    K = 1.0
    s0_norm = 1.0
    q_bs = float(bs_call_price(s0_norm, K, T, sigma_bs))
    keep_idx = np.arange(0, T_days + 1, rebal_every, dtype=np.int64)

    # ----- Simulate training paths to disk (chunked) -------------------------
    train_h5 = PATHS / f"sp500_T{T_days}_N{N_TRAIN}_seed{seed}_train.h5"
    if not train_h5.exists():
        with StopWatch(f"  simulate GARCH paths to HDF5 (T={T_days}, N={N_TRAIN:,})"):
            simulate_gjr_garch_chunked(
                fit, s0=s0_norm, n_paths=N_TRAIN, n_steps=T_days,
                cache_path=train_h5, chunk_paths=CHUNK_PATHS, seed=seed,
            )
    else:
        print(f"  reusing cached HDF5 {train_h5.name}")

    # ----- Training (streaming from HDF5) ------------------------------------
    # Two architectural fixes vs. the baseline (which structurally lost to BS
    # by 14x at T=240 even at article-scale N=2e7):
    #   (a) 2 features [log(S), log(sigma_GARCH)] instead of log(S) alone --
    #       eliminates the information asymmetry vs the BS practitioner which
    #       gets sigma_path from the realised-vol filter.
    #   (b) variant="simpler" (Markovian per-step network) instead of
    #       "semi_recurrent" -- the holding-feedback signal of the recurrent
    #       variant was preventing the network from learning the (Markovian)
    #       BS delta function; smoke test at N=200k showed ratio 12.56 ->
    #       0.94 from this change alone, with hidden=(40,40) instead of (20,20).
    torch.manual_seed(seed)
    strategy = HedgingStrategy(
        n_steps=n_rebal,
        feature_dim=2,
        d=1,
        hidden_dims=(40, 40),
        variant="simpler",
        normalisation="batch",
    )
    cost = NoCost()
    garch_params = dict(
        omega=fit.omega, alpha=fit.alpha, beta=fit.beta, gamma=fit.gamma,
        mu=fit.mu, sigma2_0=fit.last_sigma2,
    )

    ckpt_dir = MODELS / f"sp500_T{T_days}_N{N_TRAIN}_seed{seed}_ckpt"
    with StopWatch(f"  train streaming (T={T_days}, N={N_TRAIN:,}, {EPOCHS} epochs)"):
        train_streaming(
            strategy=strategy,
            risk_measure=risk_measure,
            cost_fn=cost,
            h5_path=train_h5,
            keep_idx=keep_idx,
            K=K,
            p0=q_bs,
            n_epochs=EPOCHS,
            batch_size=BATCH,
            lr=LR,
            device=DEVICE,
            seed=seed,
            log_every=2,
            save_every=1,   # per-epoch checkpoint: T=240 epochs ~13 min, so
                            # progress stays durable across battery sleeps.
            checkpoint_dir=ckpt_dir,
            garch_params=garch_params,
            grad_clip=1.0,
        )

    # ----- Test paths (in-memory, smaller N) ---------------------------------
    with StopWatch(f"  simulate test paths (T={T_days}, N={N_TEST:,})"):
        test_sim = simulate_gjr_garch(fit, s0=s0_norm, n_paths=N_TEST, n_steps=T_days, seed=seed + 11)
    test_S_full = test_sim["S"]
    test_S = test_S_full[:, keep_idx]
    payoff_test = np.maximum(test_S[:, -1] - K, 0.0)
    # 2nd feature: GARCH conditional vol at rebalancing dates
    test_log_rets = np.diff(np.log(test_S_full), axis=1)
    test_sigma2 = realized_vol_filter(
        test_log_rets,
        omega=fit.omega, alpha=fit.alpha, beta=fit.beta, gamma=fit.gamma,
        mu=fit.mu, sigma2_0=fit.last_sigma2,
    )
    test_sigma_annual = np.sqrt(test_sigma2 * 252.0)[:, keep_idx]
    feat_test = np.stack(
        [np.log(test_S[:, :-1]), np.log(test_sigma_annual[:, :-1])],
        axis=-1,
    )
    price_test = test_S[..., None]

    evaluator = Evaluator(device=DEVICE)
    rep_deep = evaluator.evaluate(
        strategy,
        to_tensor(feat_test), to_tensor(price_test), to_tensor(payoff_test),
        cost, risk_measure=risk_measure, p0=q_bs,
    )

    # ----- Black-Scholes (daily-recalibrated) baseline -----------------------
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
        K=K, times_in_years=times_in_years, T=T,
    )
    diffs = test_sim["S"][:, keep_idx][:, 1:] - test_sim["S"][:, keep_idx][:, :-1]
    bs_gains = (bs_holdings * diffs).sum(axis=-1)
    bs_pnl = -payoff_test + q_bs + bs_gains

    out = {
        "T_days": T_days,
        "rebal_every": rebal_every,
        "n_train_paths": N_TRAIN,
        "n_test_paths": N_TEST,
        "epochs": EPOCHS,
        "lr": LR,
        "batch": BATCH,
        "garch_fit": {
            "mu": fit.mu, "omega": fit.omega, "alpha": fit.alpha,
            "beta": fit.beta, "gamma": fit.gamma, "nu": fit.nu,
            "log_likelihood": fit.log_likelihood,
        },
        "sigma_bs": sigma_bs,
        "q_bs": q_bs,
        "deep_mean_pnl": rep_deep.summary["mean"],
        "deep_mse": rep_deep.summary["mse"],
        "deep_cvar_99": rep_deep.summary["cvar_0.99"],
        "bs_mean_pnl": float(bs_pnl.mean()),
        "bs_mse": float((bs_pnl**2).mean()),
        "bs_cvar_99": float(-np.sort(bs_pnl)[: max(1, int(0.01 * bs_pnl.size))].mean()),
        "deep_pnl_sample": rep_deep.pnl.numpy()[:5000].tolist(),
        "bs_pnl_sample": bs_pnl[:5000].tolist(),
    }
    return out, rep_deep.pnl.numpy(), bs_pnl


def _figure_12(out_30: dict, deep_pnl: np.ndarray, bs_pnl: np.ndarray, T_days: int) -> None:
    plot_hedging_error_histogram(
        {"Deep hedge": deep_pnl, "Black-Scholes (daily)": bs_pnl},
        title=f"Section 5.5 — S&P500, T_days = {T_days} (N={out_30['n_train_paths']:,})",
        out_path=FIGS / f"fig_5_5_pnl_hist_T{T_days}.png",
        bins=80,
        annotate={
            "BS mean P&L": f"{out_30['bs_mean_pnl']:+.4f}",
            "Deep mean P&L": f"{out_30['deep_mean_pnl']:+.4f}",
            "BS MSE": f"{out_30['bs_mse']:.6f}",
            "Deep MSE": f"{out_30['deep_mse']:.6f}",
            "q (BS)": f"{out_30['q_bs']:.4f}",
        },
    )


def run() -> dict:
    ensure_dirs()
    closes = download_sp500()
    log_returns = np.log(closes / closes.shift(1)).dropna().values
    print(f"Downloaded {len(closes)} closes, {len(log_returns)} log-returns.")

    out: dict = {"data_start": str(closes.index[0]), "data_end": str(closes.index[-1])}

    print(f"\nT_days = 30 (weekly rebalancing) — 0.75-CVaR, N={N_TRAIN:,}")
    rebal30 = 5
    res30, deep_pnl_30, bs_pnl_30 = train_window(
        T_days=30, log_returns=log_returns, seed=900,
        risk_measure=CVaR(alpha=0.75),
        rebal_every=rebal30,
    )
    out["T_30"] = res30
    _figure_12(res30, deep_pnl_30, bs_pnl_30, T_days=30)

    print(f"\nT_days = 240 (bi-weekly rebalancing) — MSE, N={N_TRAIN:,}")
    rebal240 = 10
    res240, deep_pnl_240, bs_pnl_240 = train_window(
        T_days=240, log_returns=log_returns, seed=910,
        risk_measure=MeanVariance(),
        rebal_every=rebal240,
    )
    out["T_240"] = res240
    _figure_12(res240, deep_pnl_240, bs_pnl_240, T_days=240)

    save_table(TABLES / "exp_5_5_sp500.json", out)
    return out


if __name__ == "__main__":
    out = run()
    print()
    print(f"T = 30 days: deep MSE={out['T_30']['deep_mse']:.6f}, BS MSE={out['T_30']['bs_mse']:.6f}")
    print(f"T = 240 days: deep MSE={out['T_240']['deep_mse']:.6f}, BS MSE={out['T_240']['bs_mse']:.6f}")
