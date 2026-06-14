"""Experiment 5.4 — High-dimensional 5-Heston model.

We replicate the scalability test of Section 5.4 of Buehler et al. (2019).

Setup:
    - Five independent Heston models with the parameters of Section 5.2.
    - The market has d = 10 hedging instruments (5 spots + 5 variance swaps).
    - Payoff Z = sum_{h=1}^{5} (S^{2h-1}_T - K)^+ with K = 100.
    - No transaction costs (frictionless).
    - Risk measure: variance-optimal, ell(x) = x^2 (equation 4 of the paper).
    - We compare the wall-clock time of training on the full 5-asset problem
      (n_H = 5) versus a single Heston (n_H = 1).
    - We verify the variance decoupling bound (eq. 36):

          E[(-Z + p_0 + (delta . S)_T)^2] <= 5 * E_single[-Z + p_0 + (delta_single . S)_T)^2]
"""
from __future__ import annotations

import math
import time

import matplotlib.pyplot as plt
import numpy as np
import torch

from deep_hedging.costs import NoCost
from deep_hedging.markets import (
    HestonParams,
    HestonSimulator,
    variance_swap_price,
)
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import MeanVariance
from deep_hedging.training import Trainer, TrainConfig, Evaluator

from _common import (
    ensure_dirs,
    PATHS,
    FIGS,
    TABLES,
    save_table,
    StopWatch,
    to_tensor,
)


HESTON = HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
K = 100.0
T = 30.0 / 365.0
N_STEPS = 30
N_TRAIN = 800_000     # article-scale push (memory-bound: 5-Heston needs ~10 GB at N=1.5M)
N_TEST = 150_000
EPOCHS = 40
BATCH = 1024
LR = 5e-3
DEVICE = "cpu"


def simulate_multi_heston(n_models: int, n_paths: int, seed: int) -> dict:
    """Run ``n_models`` independent Heston simulations and stack the assets."""
    S1_all = np.zeros((n_paths, N_STEPS + 1, n_models), dtype=np.float32)
    V_all = np.zeros((n_paths, N_STEPS + 1, n_models), dtype=np.float32)
    S2_all = np.zeros((n_paths, N_STEPS + 1, n_models), dtype=np.float32)
    sim = HestonSimulator(HESTON)
    for h in range(n_models):
        out = sim.simulate(n_paths, N_STEPS, T, seed=seed + 100 * h)
        S1_all[..., h] = out["S"]
        V_all[..., h] = out["V"]
        S2_all[..., h] = variance_swap_price(
            out["t"], out["V"], out["IV"], T, HESTON.alpha, HESTON.b
        )
    return {"S1": S1_all, "V": V_all, "S2": S2_all, "t": out["t"]}


def build_tensors(sim: dict, n_models: int, K: float):
    """Stack spot and variance swap, build features and payoff."""
    S1 = sim["S1"]
    V = sim["V"]
    S2 = sim["S2"]
    # features I_k = (log S^(1)_k, V^(1)_k, ..., log S^(n)_k, V^(n)_k) per the paper's convention
    feats = np.concatenate(
        [
            np.log(S1[:, :-1, :]),
            V[:, :-1, :],
        ],
        axis=-1,
    )  # (N, n, 2*n_models)
    # Prices for trading: spot then variance swap, all stacked
    prices = np.concatenate([S1, S2], axis=-1)  # (N, n+1, 2*n_models)
    # Payoff: sum of call payoffs on each spot
    payoff = np.maximum(S1[:, -1, :] - K, 0.0).sum(axis=-1)
    return feats, prices, payoff


def train_variance_optimal(feat_t, price_t, payoff_t, p0_q, feature_dim, d, hidden, label):
    """Variance-optimal hedge: minimise E[(-Z + p_0 + (delta.S)_T)^2]."""
    torch.manual_seed(0)
    strategy = HedgingStrategy(
        n_steps=feat_t.shape[1],
        feature_dim=feature_dim,
        d=d,
        hidden_dims=(hidden, hidden),
        variant="semi_recurrent",
        normalisation="batch",
    )
    risk = MeanVariance()
    cost = NoCost()
    cfg = TrainConfig(
        n_epochs=EPOCHS,
        batch_size=BATCH,
        lr=LR,
        device=DEVICE,
        seed=0,
        p0=p0_q,
        progress=False,
        log_every=5,
    )
    trainer = Trainer(strategy, risk, cost, cfg)
    t0 = time.time()
    history = trainer.fit(feat_t, price_t, payoff_t)
    dt = time.time() - t0
    print(f"  [{label}] training done in {dt:.1f}s")
    return strategy, risk, cost, history, dt


def run() -> dict:
    ensure_dirs()
    out: dict = {}

    # ------------------ Single Heston benchmark (n_H = 1) ---------------------
    print("\n[n_H = 1] single Heston")
    sim1_train = simulate_multi_heston(1, N_TRAIN, seed=101)
    sim1_test = simulate_multi_heston(1, N_TEST, seed=102)
    feat_train, price_train, payoff_train = build_tensors(sim1_train, 1, K)
    feat_test, price_test, payoff_test = build_tensors(sim1_test, 1, K)
    q1 = float(payoff_test.mean())
    print(f"  q (single)  ≈ {q1:.4f}")
    feat_train_t = to_tensor(feat_train)
    feat_test_t = to_tensor(feat_test)
    price_train_t = to_tensor(price_train)
    price_test_t = to_tensor(price_test)
    payoff_train_t = to_tensor(payoff_train)
    payoff_test_t = to_tensor(payoff_test)

    # Single-asset hidden dimension follows the article: N_1 = N_2 = d + 15
    d1 = 2  # spot + var swap for a single Heston
    hidden_single = d1 + 15
    strat_single, risk_single, cost_single, hist_single, t_single = train_variance_optimal(
        feat_train_t, price_train_t, payoff_train_t,
        p0_q=q1, feature_dim=2, d=d1, hidden=hidden_single, label="n_H=1",
    )
    eval = Evaluator(device=DEVICE)
    rep_single = eval.evaluate(
        strat_single, feat_test_t, price_test_t, payoff_test_t,
        cost_single, risk_measure=risk_single, p0=q1,
    )
    single_mse = rep_single.summary["mse"]
    print(f"  single MSE = {single_mse:.6f}")

    # ------------------ Five-Heston (n_H = 5) --------------------------------
    print("\n[n_H = 5] five independent Hestons")
    sim5_train = simulate_multi_heston(5, N_TRAIN, seed=201)
    sim5_test = simulate_multi_heston(5, N_TEST, seed=202)
    feat_train_5, price_train_5, payoff_train_5 = build_tensors(sim5_train, 5, K)
    feat_test_5, price_test_5, payoff_test_5 = build_tensors(sim5_test, 5, K)
    q5 = float(payoff_test_5.mean())
    print(f"  q (sum of 5) ≈ {q5:.4f}")

    feat_train_t5 = to_tensor(feat_train_5)
    feat_test_t5 = to_tensor(feat_test_5)
    price_train_t5 = to_tensor(price_train_5)
    price_test_t5 = to_tensor(price_test_5)
    payoff_train_t5 = to_tensor(payoff_train_5)
    payoff_test_t5 = to_tensor(payoff_test_5)

    # Per the paper N_1 = N_2 = 12 * n_H = 60 for n_H = 5
    d5 = 10
    hidden_multi = 12 * 5
    strat_multi, risk_multi, cost_multi, hist_multi, t_multi = train_variance_optimal(
        feat_train_t5, price_train_t5, payoff_train_t5,
        p0_q=q5, feature_dim=10, d=d5, hidden=hidden_multi, label="n_H=5",
    )
    rep_multi = eval.evaluate(
        strat_multi, feat_test_t5, price_test_t5, payoff_test_t5,
        cost_multi, risk_measure=risk_multi, p0=q5,
    )
    multi_mse = rep_multi.summary["mse"]
    print(f"  multi MSE  = {multi_mse:.6f}")
    print(f"  decoupling bound: 5 * single_mse = {5 * single_mse:.6f}")
    print(f"  multi_mse / (5 * single_mse) = {multi_mse / (5 * single_mse):.4f}")

    # Training curves
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot(hist_single["loss"], label=f"n_H = 1 (best={min(hist_single['loss']):.4f})")
    ax.plot(hist_multi["loss"], label=f"n_H = 5 (best={min(hist_multi['loss']):.4f})")
    ax.set_xlabel("epoch")
    ax.set_ylabel("training MSE")
    ax.set_yscale("log")
    ax.set_title("Section 5.4 — High-dim training curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "fig_5_4_training_loss.png", dpi=150)
    plt.close(fig)

    out["single"] = {
        "q": q1,
        "mse": single_mse,
        "wallclock_s": t_single,
        "n_params": sum(p.numel() for p in strat_single.parameters()),
    }
    out["multi5"] = {
        "q": q5,
        "mse": multi_mse,
        "wallclock_s": t_multi,
        "n_params": sum(p.numel() for p in strat_multi.parameters()),
    }
    out["decoupling_bound_5x_single"] = 5 * single_mse
    out["ratio_multi_over_5xsingle"] = multi_mse / (5 * single_mse)
    out["epochs"] = EPOCHS
    out["n_train"] = N_TRAIN
    out["n_test"] = N_TEST
    save_table(TABLES / "exp_5_4_high_dim.json", out)
    return out


if __name__ == "__main__":
    out = run()
    print()
    print("Decoupling bound check (eq 36):")
    print(f"  multi_mse <= 5 * single_mse ?  -> {out['multi5']['mse']:.4f} vs {out['decoupling_bound_5x_single']:.4f}")
