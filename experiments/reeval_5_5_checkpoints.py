"""Re-evaluate the stored Section-5.5 checkpoints; dump FULL P&L vectors.

The training runs of exp_5_5_sp500.py and exp_5_5_sp500_multiseed.py
store only 5,000-point P&L subsamples in their JSONs -- too thin for
bootstrap confidence intervals on tail statistics (a 0.99-CVaR on 5,000
points rests on ~50 tail observations).  This script reloads the final
checkpoint of every stored 5.5 run, regenerates the exact test sets
(deterministic: same GARCH fit, same seeds), re-evaluates deep and
Black-Scholes hedges, and stores the full 200,000-point P&L vectors
under results/tables/pnl/ for experiments/bootstrap_cis.py.

No retraining happens here; wall-clock is dominated by test-path
simulation (~1 min per run).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from deep_hedging.benchmarks import practitioner_bs_hedge, realized_vol_filter
from deep_hedging.costs import NoCost
from deep_hedging.markets import bs_call_price, fit_gjr_garch, simulate_gjr_garch
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import CVaR, MeanVariance
from deep_hedging.training import Evaluator

from _common import ensure_dirs, MODELS, TABLES, StopWatch, to_tensor
from exp_5_5_sp500 import download_sp500, realized_vol_train

N_TEST = 200_000
PNL_DIR = TABLES / "pnl"

# (label, T_days, rebal_every, n_train, train_seed, ckpt_dir, risk_factory)
RUNS = [
    ("T240_N20M_seed910", 240, 10, 20_000_000, 910,
     "sp500_T240_N20000000_seed910_ckpt", MeanVariance),
    ("T30_N20M_seed900", 30, 5, 20_000_000, 900,
     "sp500_T30_N20000000_seed900_ckpt", lambda: CVaR(alpha=0.75)),
] + [
    (f"T240_N5M_seed{s}", 240, 10, 5_000_000, s,
     f"sp500_ms_T240_seed{s}_ckpt", MeanVariance)
    for s in (1, 7, 42, 101, 2026)
]


def latest_checkpoint(ckpt_dir: Path) -> Path:
    ckpts = sorted(ckpt_dir.glob("strategy_epoch_*.pt"))
    if not ckpts:
        raise FileNotFoundError(f"no checkpoints in {ckpt_dir}")
    return ckpts[-1]


def reeval_one(label: str, T_days: int, rebal_every: int, n_train: int,
               seed: int, ckpt_dir: Path, risk_factory) -> dict:
    closes = download_sp500()
    log_returns = np.diff(np.log(closes.values))
    train_returns = log_returns[:-T_days]
    fit = fit_gjr_garch(train_returns)
    sigma_bs = realized_vol_train(train_returns)

    n_rebal = max(1, T_days // rebal_every)
    times = np.linspace(0.0, T_days / 252.0, n_rebal + 1, dtype=np.float64)
    T = float(times[-1])
    K = 1.0
    q_bs = float(bs_call_price(1.0, K, T, sigma_bs))
    keep_idx = np.arange(0, T_days + 1, rebal_every, dtype=np.int64)

    strategy = HedgingStrategy(
        n_steps=n_rebal, feature_dim=2, d=1,
        hidden_dims=(40, 40), variant="simpler", normalisation="batch",
    )
    ckpt = latest_checkpoint(ckpt_dir)
    state = torch.load(ckpt, map_location="cpu", weights_only=False)
    strategy.load_state_dict(state["strategy"])

    with StopWatch(f"  [{label}] simulate {N_TEST:,} test paths"):
        test_sim = simulate_gjr_garch(
            fit, s0=1.0, n_paths=N_TEST, n_steps=T_days, seed=seed + 11,
        )
    S_full = test_sim["S"]
    S = S_full[:, keep_idx]
    payoff = np.maximum(S[:, -1] - K, 0.0)
    log_rets = np.diff(np.log(S_full), axis=1)
    sigma2 = realized_vol_filter(
        log_rets, omega=fit.omega, alpha=fit.alpha, beta=fit.beta,
        gamma=fit.gamma, mu=fit.mu, sigma2_0=fit.last_sigma2,
    )
    sigma_annual = np.sqrt(sigma2 * 252.0)[:, keep_idx]
    feat = np.stack([np.log(S[:, :-1]), np.log(sigma_annual[:, :-1])], axis=-1)
    price = S[..., None]

    risk = risk_factory()
    rep = Evaluator(device="cpu").evaluate(
        strategy, to_tensor(feat), to_tensor(price), to_tensor(payoff),
        NoCost(), risk_measure=risk, p0=q_bs,
    )

    bs_holdings = practitioner_bs_hedge(
        S=S, sigma=sigma_annual, K=K, times_in_years=times, T=T,
    )
    diffs = S[:, 1:] - S[:, :-1]
    bs_pnl = -payoff + q_bs + (bs_holdings * diffs).sum(axis=-1)
    deep_pnl = rep.pnl.numpy()

    np.savez_compressed(PNL_DIR / f"sp500_{label}_pnl.npz",
                        deep=deep_pnl, bs=bs_pnl)
    return {
        "label": label,
        "checkpoint": ckpt.name,
        "T_days": T_days,
        "n_train": n_train,
        "train_seed": seed,
        "test_seed": seed + 11,
        "n_test": N_TEST,
        "q_bs": q_bs,
        "deep_mse": float((deep_pnl ** 2).mean()),
        "bs_mse": float((bs_pnl ** 2).mean()),
        "deep_mean_pnl": float(deep_pnl.mean()),
        "bs_mean_pnl": float(bs_pnl.mean()),
        "deep_cvar_99": float(-np.sort(deep_pnl)[: max(1, int(0.01 * deep_pnl.size))].mean()),
        "bs_cvar_99": float(-np.sort(bs_pnl)[: max(1, int(0.01 * bs_pnl.size))].mean()),
    }


def run() -> dict:
    ensure_dirs()
    PNL_DIR.mkdir(parents=True, exist_ok=True)
    jpath = TABLES / "reeval_5_5.json"
    out: dict = {"runs": []}
    if jpath.exists():
        try:
            out = json.loads(jpath.read_text())
        except Exception:
            pass
    done = {r["label"] for r in out.get("runs", [])}

    for label, T_days, rebal, n_train, seed, ckpt_name, risk_factory in RUNS:
        if label in done:
            print(f"[{label}] resumed (skipped)")
            continue
        ckpt_dir = MODELS / ckpt_name
        if not ckpt_dir.exists():
            print(f"[{label}] checkpoint dir missing, skipped: {ckpt_dir}")
            continue
        res = reeval_one(label, T_days, rebal, n_train, seed, ckpt_dir, risk_factory)
        print(f"[{label}] deep MSE={res['deep_mse']:.3e}  BS MSE={res['bs_mse']:.3e}"
              f"  ratio={res['deep_mse'] / res['bs_mse']:.3f}")
        out["runs"].append(res)
        jpath.write_text(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    run()
