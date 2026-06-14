"""Section 5.5, T_days = 30: the article's HISTORICAL-WINDOW protocol.

The article's T = 30 claim (p.1289-1290) is NOT a simulated-path MSE
comparison: it repeats the whole experiment over 300 time windows
shifted into the past (the oldest using data from 12 June 2007 to
10 April 2012), trains with the alpha = 0.75 CVaR objective, and
evaluates both hedges on the REAL index path of each window's final 30
days.  This yields 300 hedging errors on historical data; the paper
reports mean terminal P&L 4.3 (deep) vs 3.2 (Black-Scholes), in index
points.

Protocol per window (1218 closes = 1217 daily returns, like the base
experiment):
  * first 1187 returns: GJR-GARCH(1,1)-t MLE fit + realised-vol sigma_BS;
  * simulate N_TRAIN paths from the fit, train the deep hedge
    (weekly rebalancing, n_rebal = 6, alpha = 0.75 CVaR);
  * evaluate deep and daily-recalibrated BS on the window's real final
    30 days; record terminal P&L in INDEX POINTS (normalised P&L x S0).

Training is necessarily lighter than the base experiment (300 windows):
N_TRAIN = 2.5e5 paths, 20 epochs per window (~30 s each, ~3 h total).
Window-ends are evenly spaced between 10 April 2012 and 2 January 2018
so the oldest window matches the article's stated range.  Resume-safe
per window.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from deep_hedging.benchmarks import practitioner_bs_hedge, realized_vol_filter
from deep_hedging.costs import NoCost
from deep_hedging.markets import bs_call_price, fit_gjr_garch, simulate_gjr_garch
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import CVaR
from deep_hedging.training import Evaluator, TrainConfig, Trainer

from _common import TABLES, ensure_dirs, StopWatch, to_tensor

DATA = Path(__file__).resolve().parents[1] / "data" / "sp500"

T_DAYS = 30
REBAL_EVERY = 5            # weekly, as in the article
N_RET = 1217               # returns per window, as in the base experiment
N_WINDOWS = 300
N_TRAIN = 250_000
EPOCHS = 20
BATCH = 1024
LR = 5e-4
GRAD_CLIP = 1.0
OLDEST_END = "2012-04-10"  # article: oldest window ends 10 Apr 2012

JPATH = TABLES / "exp_5_5_historical.json"


def load_closes() -> pd.Series:
    return pd.read_parquet(DATA / "GSPC_close_full.parquet")["close"]


def one_window(closes: pd.Series, end_idx: int, seed: int) -> dict:
    """Train on window [end_idx-1217 .. end_idx-30], hedge the last 30 days."""
    window = closes.iloc[end_idx - N_RET - 1: end_idx + 1].values  # 1218 closes
    log_returns = np.diff(np.log(window))                          # 1217 returns
    train_returns = log_returns[:-T_DAYS]
    fit = fit_gjr_garch(train_returns)
    sigma_bs = float(train_returns.std() * np.sqrt(252.0))

    n_rebal = max(1, T_DAYS // REBAL_EVERY)
    times = np.linspace(0.0, T_DAYS / 252.0, n_rebal + 1, dtype=np.float64)
    T = float(times[-1])
    K = 1.0
    q_bs = float(bs_call_price(1.0, K, T, sigma_bs))
    keep_idx = np.arange(0, T_DAYS + 1, REBAL_EVERY, dtype=np.int64)

    # ----- train on simulated paths ----------------------------------------
    sim = simulate_gjr_garch(fit, s0=1.0, n_paths=N_TRAIN, n_steps=T_DAYS,
                             seed=seed)
    S_full = sim["S"]
    S = S_full[:, keep_idx]
    payoff = np.maximum(S[:, -1] - K, 0.0)
    lr_tr = np.diff(np.log(S_full), axis=1)
    sigma2 = realized_vol_filter(
        lr_tr, omega=fit.omega, alpha=fit.alpha, beta=fit.beta,
        gamma=fit.gamma, mu=fit.mu, sigma2_0=fit.last_sigma2,
    )
    sigma_ann = np.sqrt(sigma2 * 252.0)[:, keep_idx]
    feat = np.stack([np.log(S[:, :-1]), np.log(sigma_ann[:, :-1])], axis=-1)

    torch.manual_seed(seed)
    # LayerNorm, not BatchNorm: the article's batch-statistics BN cannot be
    # deployed on a SINGLE real path (batch of one) -- which is precisely
    # what this historical protocol requires.  LayerNorm normalises per
    # sample and is deployable path-by-path.
    strat = HedgingStrategy(
        n_steps=n_rebal, feature_dim=2, d=1,
        hidden_dims=(40, 40), variant="simpler", normalisation="layer",
    )
    risk = CVaR(alpha=0.75)
    cfg = TrainConfig(n_epochs=EPOCHS, batch_size=BATCH, lr=LR, device="cpu",
                      seed=seed, progress=False, log_every=0,
                      grad_clip=GRAD_CLIP, p0=q_bs)
    Trainer(strat, risk, NoCost(), cfg).fit(
        to_tensor(feat), to_tensor(S[..., None]), to_tensor(payoff))

    # ----- evaluate on the REAL final-30-day path --------------------------
    real = window[-(T_DAYS + 1):]                  # 31 closes
    s0 = float(real[0])
    real_norm = real / s0
    real_S = real_norm[keep_idx]
    real_payoff = max(real_S[-1] - K, 0.0)
    real_lr = np.diff(np.log(real_norm))[None, :]  # (1, 30)
    real_sigma2 = realized_vol_filter(
        real_lr, omega=fit.omega, alpha=fit.alpha, beta=fit.beta,
        gamma=fit.gamma, mu=fit.mu, sigma2_0=fit.last_sigma2,
    )
    real_sigma_ann = np.sqrt(real_sigma2 * 252.0)[0, keep_idx]
    real_feat = np.stack(
        [np.log(real_S[:-1]), np.log(real_sigma_ann[:-1])], axis=-1)[None, ...]

    rep = Evaluator(device="cpu").evaluate(
        strat, to_tensor(real_feat), to_tensor(real_S[None, :, None]),
        to_tensor(np.array([real_payoff])),
        NoCost(), risk_measure=None, p0=q_bs,
    )
    deep_pnl_points = float(rep.pnl.numpy()[0]) * s0

    bs_holdings = practitioner_bs_hedge(
        S=real_S[None, :], sigma=real_sigma_ann[None, :],
        K=K, times_in_years=times, T=T,
    )
    diffs = real_S[None, 1:] - real_S[None, :-1]
    bs_pnl = -real_payoff + q_bs + (bs_holdings * diffs).sum(axis=-1)
    bs_pnl_points = float(bs_pnl[0]) * s0

    return {
        "end_date": str(closes.index[end_idx].date()),
        "s0": s0,
        "q_bs": q_bs,
        "deep_pnl_points": deep_pnl_points,
        "bs_pnl_points": bs_pnl_points,
    }


def run() -> dict:
    ensure_dirs()
    closes = load_closes()
    dates = closes.index
    oldest_end_idx = int(np.searchsorted(dates, pd.Timestamp(OLDEST_END)))
    last_end_idx = len(closes) - 1
    assert oldest_end_idx - N_RET - 1 >= 0, "extended data series too short"
    end_indices = np.unique(
        np.linspace(oldest_end_idx, last_end_idx, N_WINDOWS).astype(int))
    print(f"5.5 historical-window protocol: {len(end_indices)} windows, "
          f"{dates[end_indices[0]].date()} .. {dates[end_indices[-1]].date()}")

    state: dict = {"windows": []}
    if JPATH.exists():
        try:
            state = json.loads(JPATH.read_text())
        except Exception:
            pass
    done = {w["end_date"] for w in state.get("windows", [])}

    def write_summary() -> dict:
        ws = state["windows"]
        deep = np.array([w["deep_pnl_points"] for w in ws])
        bs = np.array([w["bs_pnl_points"] for w in ws])
        state.update({
            "section": "5.5 historical windows (T=30, alpha=0.75)",
            "protocol": "article p.1289-1290: rolling windows, real-path evaluation",
            "n_windows": len(ws),
            "n_train_per_window": N_TRAIN,
            "epochs": EPOCHS,
            "batch": BATCH,
            "lr": LR,
            "rebal_every": REBAL_EVERY,
            "normalisation": "layer",  # batch-stats BN is undeployable on a single real path
            "deep_mean_pnl": float(deep.mean()) if len(ws) else None,
            "bs_mean_pnl": float(bs.mean()) if len(ws) else None,
            "deep_mse_points": float((deep ** 2).mean()) if len(ws) else None,
            "bs_mse_points": float((bs ** 2).mean()) if len(ws) else None,
            "deep_std_pnl": float(deep.std(ddof=1)) if len(ws) > 1 else None,
            "bs_std_pnl": float(bs.std(ddof=1)) if len(ws) > 1 else None,
        })
        JPATH.write_text(json.dumps(state, indent=2))
        return state

    for i, end_idx in enumerate(end_indices):
        end_date = str(dates[end_idx].date())
        if end_date in done:
            continue
        with StopWatch(f"[{i + 1}/{len(end_indices)}] window ending {end_date}"):
            w = one_window(closes, int(end_idx), seed=10_000 + i)
        state["windows"].append(w)
        if (i + 1) % 5 == 0 or i + 1 == len(end_indices):
            s = write_summary()
            print(f"  running means (points): deep {s['deep_mean_pnl']:+.2f}  "
                  f"BS {s['bs_mean_pnl']:+.2f}   (article: +4.3 / +3.2)")
        else:
            write_summary()

    s = write_summary()
    print(f"\n{s['n_windows']} windows: mean P&L deep = {s['deep_mean_pnl']:+.3f}, "
          f"BS = {s['bs_mean_pnl']:+.3f} points  (article: +4.3 / +3.2)")
    return s


if __name__ == "__main__":
    run()
