"""Extension 1 — LSTM/GRU vs the article's semi-recurrent feed-forward.

Compares (i) the article's parametrisation, which uses *disjoint* per-step
networks with the previous holding fed as an additional input, to (ii) a
true recurrent architecture (LSTM and GRU) with **shared weights** across
time.

Setup matches Section 5.3a: Heston with eps = 0.01 proportional cost, 0.99-CVaR.
"""
from __future__ import annotations

import sys
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_hedging.costs import ProportionalCost
from deep_hedging.markets import HestonParams
from deep_hedging.networks import HedgingStrategy, RecurrentHedgingStrategy
from deep_hedging.risk_measures import CVaR
from deep_hedging.training import Evaluator, TrainConfig, Trainer

from _common import (
    ensure_dirs,
    FIGS,
    TABLES,
    PATHS,
    plot_hedging_error_histogram,
    save_table,
    setup_call_features_and_prices,
    simulate_heston_with_var_swap,
    StopWatch,
    to_tensor,
)


HESTON = HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
K = 100.0
T = 30.0 / 365.0
N_STEPS = 30
N_TRAIN = 500_000
N_TEST = 100_000
EPS = 0.01
EPOCHS = 25
BATCH = 1024
LR = 5e-3
DEVICE = "cpu"


def train_and_eval(strategy, label, feat_t, price_t, payoff_t, cost, feat_test, price_test, payoff_test):
    risk = CVaR(alpha=0.99)
    cfg = TrainConfig(
        n_epochs=EPOCHS, batch_size=BATCH, lr=LR, device=DEVICE,
        seed=0, progress=False, log_every=5,
    )
    trainer = Trainer(strategy, risk, cost, cfg)
    t0 = time.time()
    trainer.fit(feat_t, price_t, payoff_t)
    dt = time.time() - t0
    eval_ = Evaluator(device=DEVICE)
    rep = eval_.evaluate(strategy, feat_test, price_test, payoff_test, cost, risk_measure=risk)
    print(f"  [{label}] trained in {dt:.1f}s; CVaR_0.99 = {rep.summary['cvar_0.99']:.4f}, p_0^theta = {rep.summary['risk']:.4f}")
    return rep, dt, risk


def run() -> dict:
    ensure_dirs()
    with StopWatch("simulate Heston paths"):
        train_sim = simulate_heston_with_var_swap(HESTON, N_TRAIN, N_STEPS, T, seed=701, cache_dir=PATHS)
        test_sim = simulate_heston_with_var_swap(HESTON, N_TEST, N_STEPS, T, seed=702, cache_dir=PATHS)

    feat_train, price_train, payoff_train = setup_call_features_and_prices(train_sim, K)
    feat_test, price_test, payoff_test = setup_call_features_and_prices(test_sim, K)
    feat_train_t = to_tensor(feat_train); price_train_t = to_tensor(price_train); payoff_train_t = to_tensor(payoff_train)
    feat_test_t = to_tensor(feat_test); price_test_t = to_tensor(price_test); payoff_test_t = to_tensor(payoff_test)
    cost = ProportionalCost(epsilon=EPS)

    out: dict = {}
    pnls: dict[str, np.ndarray] = {}

    print("\n[A] semi-recurrent (article)")
    torch.manual_seed(0)
    s1 = HedgingStrategy(n_steps=N_STEPS, feature_dim=2, d=2, variant="semi_recurrent")
    rep1, dt1, risk1 = train_and_eval(
        s1, "semi-recurrent", feat_train_t, price_train_t, payoff_train_t, cost,
        feat_test_t, price_test_t, payoff_test_t,
    )
    out["semi_recurrent"] = {
        "wallclock_s": dt1,
        "n_params": sum(p.numel() for p in s1.parameters()),
        "cvar99": rep1.summary["cvar_0.99"],
        "mean_pnl": rep1.summary["mean"],
        "p0": rep1.summary["risk"],
    }
    pnls["semi-recurrent"] = (rep1.pnl + rep1.summary["risk"]).numpy()

    for cell, label_key in [("lstm", "lstm"), ("gru", "gru")]:
        print(f"\n[B] true recurrent: {cell.upper()}")
        torch.manual_seed(0)
        s2 = RecurrentHedgingStrategy(
            n_steps=N_STEPS, feature_dim=2, d=2, hidden_size=32, cell_type=cell
        )
        rep2, dt2, risk2 = train_and_eval(
            s2, cell.upper(), feat_train_t, price_train_t, payoff_train_t, cost,
            feat_test_t, price_test_t, payoff_test_t,
        )
        out[label_key] = {
            "wallclock_s": dt2,
            "n_params": sum(p.numel() for p in s2.parameters()),
            "cvar99": rep2.summary["cvar_0.99"],
            "mean_pnl": rep2.summary["mean"],
            "p0": rep2.summary["risk"],
        }
        pnls[cell.upper()] = (rep2.pnl + rep2.summary["risk"]).numpy()

    plot_hedging_error_histogram(
        pnls,
        title="Extension 1 — LSTM/GRU vs semi-recurrent (eps=0.01, 0.99-CVaR)",
        out_path=FIGS / "fig_ext_1_lstm_vs_feedforward.png",
        bins=120,
        xlim=(-5.0, 200.0),
        annotate={
            "p_0 (semi-rec)": f"{out['semi_recurrent']['p0']:.2f}",
            "p_0 (LSTM)": f"{out['lstm']['p0']:.2f}",
            "p_0 (GRU)": f"{out['gru']['p0']:.2f}",
        },
    )

    save_table(TABLES / "ext_1_lstm.json", out)
    return out


if __name__ == "__main__":
    run()
