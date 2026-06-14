"""Section 5.5 at FULL article scale (N = 2e7) with multiple seeds.

The headline reproduction claim (deep < BS at T = 240, N = 2e7) rested
on a single seed (910).  This script adds fresh seeds at the same
N = 2e7 so the headline carries error bars at the article's own scale,
for both horizons:

    python rerun_5_5_20M_multiseed.py --t-days 240   (~5 h / seed)
    python rerun_5_5_20M_multiseed.py --t-days 30    (~1 h / seed)

Each seed needs a transient ~19 GB (T=240) HDF5 path cache; it is
deleted right after training (--keep-h5 to keep).  Training paths are
simulated per seed (seed s), test paths with seed s + 11 -- fully
independent across seeds.  Full P&L vectors are stored for bootstrap
CIs.  Per-seed resume via the output JSON.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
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
from deep_hedging.risk_measures import CVaR, MeanVariance
from deep_hedging.training import Evaluator

from _common import MODELS, PATHS, TABLES, ensure_dirs, StopWatch, to_tensor
from exp_5_5_sp500_multiseed import load_returns
from streaming import train_streaming

N_TRAIN = 20_000_000
N_TEST = 200_000
EPOCHS = 40
BATCH = 2048
LR = 1e-4
CHUNK_PATHS = 50_000
DEFAULT_SEEDS = [915, 916, 917]
PNL_DIR = TABLES / "pnl"


def one_seed(log_returns: np.ndarray, seed: int, t_days: int,
             rebal_every: int, keep_h5: bool) -> dict:
    assert t_days % rebal_every == 0, (
        f"rebal_every={rebal_every} must divide t_days={t_days} so that "
        "keep_idx and times_in_years align on the same rebalancing dates"
    )
    train_returns = log_returns[:-t_days]
    fit = fit_gjr_garch(train_returns)
    sigma_bs = float(train_returns.std() * np.sqrt(252.0))
    n_rebal = max(1, t_days // rebal_every)
    times = np.linspace(0.0, t_days / 252.0, n_rebal + 1, dtype=np.float64)
    T = float(times[-1])
    K = 1.0
    q_bs = float(bs_call_price(1.0, K, T, sigma_bs))
    keep_idx = np.arange(0, t_days + 1, rebal_every, dtype=np.int64)
    risk = MeanVariance() if t_days == 240 else CVaR(alpha=0.75)

    train_h5 = PATHS / f"sp500_T{t_days}_N{N_TRAIN}_seed{seed}_ms20.h5"
    if not train_h5.exists():
        with StopWatch(f"  simulate {N_TRAIN:,} paths to HDF5"):
            simulate_gjr_garch_chunked(
                fit, s0=1.0, n_paths=N_TRAIN, n_steps=t_days,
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
    ckpt_dir = MODELS / f"sp500_20M_T{t_days}_seed{seed}_ckpt"
    with StopWatch(f"  train streaming ({EPOCHS} epochs)"):
        train_streaming(
            strategy=strat, risk_measure=risk, cost_fn=NoCost(),
            h5_path=train_h5, keep_idx=keep_idx, K=K, p0=q_bs,
            n_epochs=EPOCHS, batch_size=BATCH, lr=LR, device="cpu",
            seed=seed, log_every=5,
            save_every=1, checkpoint_dir=ckpt_dir,
            garch_params=garch_params, grad_clip=1.0,
        )
    if not keep_h5:
        train_h5.unlink(missing_ok=True)
        print(f"  deleted {train_h5.name}")

    with StopWatch(f"  simulate {N_TEST:,} test paths"):
        test_sim = simulate_gjr_garch(
            fit, s0=1.0, n_paths=N_TEST, n_steps=t_days, seed=seed + 11)
    S_full = test_sim["S"]
    S = S_full[:, keep_idx]
    payoff = np.maximum(S[:, -1] - K, 0.0)
    lr_te = np.diff(np.log(S_full), axis=1)
    sigma2 = realized_vol_filter(
        lr_te, omega=fit.omega, alpha=fit.alpha, beta=fit.beta,
        gamma=fit.gamma, mu=fit.mu, sigma2_0=fit.last_sigma2,
    )
    sigma_ann = np.sqrt(sigma2 * 252.0)[:, keep_idx]
    feat = np.stack([np.log(S[:, :-1]), np.log(sigma_ann[:, :-1])], axis=-1)

    rep = Evaluator(device="cpu").evaluate(
        strat, to_tensor(feat), to_tensor(S[..., None]), to_tensor(payoff),
        NoCost(), risk_measure=risk, p0=q_bs,
    )
    bs_holdings = practitioner_bs_hedge(
        S=S, sigma=sigma_ann, K=K, times_in_years=times, T=T,
    )
    diffs = S[:, 1:] - S[:, :-1]
    bs_pnl = -payoff + q_bs + (bs_holdings * diffs).sum(axis=-1)
    deep_pnl = rep.pnl.numpy()
    np.savez_compressed(PNL_DIR / f"sp500_T{t_days}_N20M_seed{seed}_pnl.npz",
                        deep=deep_pnl, bs=bs_pnl)
    return {
        "seed": seed,
        "deep_mse": float((deep_pnl ** 2).mean()),
        "bs_mse": float((bs_pnl ** 2).mean()),
        "deep_beats_bs": bool((deep_pnl ** 2).mean() < (bs_pnl ** 2).mean()),
        "deep_mean_pnl": float(deep_pnl.mean()),
        "bs_mean_pnl": float(bs_pnl.mean()),
        "q_bs": q_bs,
        "sigma_bs": sigma_bs,
    }


def run(t_days: int, seeds: list[int], keep_h5: bool) -> dict:
    ensure_dirs()
    PNL_DIR.mkdir(parents=True, exist_ok=True)
    rebal_every = 10 if t_days == 240 else 5
    jpath = TABLES / f"exp_5_5_20M_multiseed_T{t_days}.json"
    print(f"5.5 N=2e7 multi-seed: T={t_days}, seeds={seeds}")

    log_returns = load_returns()
    runs: list[dict] = []
    if jpath.exists():
        try:
            runs = json.loads(jpath.read_text()).get("runs", [])
        except Exception:
            pass

    def write_summary() -> dict:
        deep = np.array([r["deep_mse"] for r in runs])
        bs = np.array([r["bs_mse"] for r in runs])
        summary = {
            "section": f"5.5 multi-seed (T={t_days}, N=2e7)",
            "n_train": N_TRAIN,
            "epochs": EPOCHS,
            "batch": BATCH,
            "lr": LR,
            "rebal_every": rebal_every,
            "risk": "MSE" if t_days == 240 else "0.75-CVaR",
            "seeds": sorted({r["seed"] for r in runs}),
            "paths_policy": "independent train (seed=s) and test (seed=s+11) per seed",
            "runs": runs,
            "deep_mse_mean": float(deep.mean()) if len(deep) else None,
            "deep_mse_std": float(deep.std(ddof=1)) if len(deep) > 1 else None,
            "bs_mse_mean": float(bs.mean()) if len(bs) else None,
            "bs_mse_std": float(bs.std(ddof=1)) if len(bs) > 1 else None,
            "deep_beats_bs_count": int(sum(r["deep_beats_bs"] for r in runs)),
        }
        jpath.write_text(json.dumps(summary, indent=2))
        return summary

    for s in seeds:
        if s in {r["seed"] for r in runs}:
            print(f"[seed {s}] resumed (skipped)")
            continue
        print(f"\n[seed {s}]")
        r = one_seed(log_returns, s, t_days, rebal_every, keep_h5)
        runs.append(r)
        print(f"  deep_mse={r['deep_mse']:.3e}  bs_mse={r['bs_mse']:.3e}  "
              f"deep<bs? {r['deep_beats_bs']}")
        write_summary()

    summary = write_summary()
    if summary["deep_mse_mean"] is not None:
        print(f"\nT={t_days}, N=2e7, {len(runs)} seeds: "
              f"deep {summary['deep_mse_mean']:.3e} ± {summary['deep_mse_std'] or 0:.1e}  "
              f"BS {summary['bs_mse_mean']:.3e}  "
              f"deep<bs {summary['deep_beats_bs_count']}/{len(runs)}")
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--t-days", type=int, default=240, choices=(30, 240))
    ap.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    ap.add_argument("--keep-h5", action="store_true")
    args = ap.parse_args()
    run(t_days=args.t_days, seeds=args.seeds, keep_h5=args.keep_h5)
