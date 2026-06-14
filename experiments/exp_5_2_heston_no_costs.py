"""Experiment 5.2 — Heston model, no transaction costs.

Reproduces Figures 2 (P&L histogram), 3 (delta surface) and 4 (recurrent vs
simpler) of Buehler, Gonon, Teichmann & Wood (2019).

Setup:
    - Z = (S^1_T - K)^+, K = s_0 = 100
    - T = 30/365 (30 trading days)
    - rho = -0.7, alpha = 1, b = 0.04, sigma = 2, v_0 = 0.04
    - Risk measure: Average value at risk at level alpha = 0.5
    - Two hedging instruments: spot S^1 and variance swap S^2
"""
from __future__ import annotations

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from deep_hedging.benchmarks import HestonModelHedge
from deep_hedging.costs import NoCost
from deep_hedging.markets import HestonParams
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import CVaR
from deep_hedging.training import Trainer, TrainConfig, Evaluator

from _common import (
    ensure_dirs,
    PATHS,
    FIGS,
    TABLES,
    plot_hedging_error_histogram,
    save_table,
    setup_call_features_and_prices,
    simulate_heston_with_var_swap,
    StopWatch,
    to_tensor,
)


# --------------------------- experiment parameters ----------------------------

HESTON = HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
K = 100.0
T = 30.0 / 365.0
N_STEPS = 30
N_TRAIN = 3_000_000
N_TEST = 500_000
N_MODEL_HEDGE = 50_000  # subset of test paths used for the model-hedge histogram
ALPHA_CVAR = 0.5
SEED_TRAIN = 1
SEED_TEST = 2
EPOCHS_SIMPLER = 50
EPOCHS_RECURRENT = 70
BATCH = 1024
LR_SIMPLER = 5e-3
LR_RECURRENT = 5e-3
DEVICE = "cpu"          # tiny network: CPU wins over MPS for this scale


def run() -> dict:
    ensure_dirs()
    print(f"Section 5.2: Heston model, no costs (alpha={ALPHA_CVAR} CVaR)")
    print(f"  N_train = {N_TRAIN}, N_test = {N_TEST}, n_steps = {N_STEPS}, T = {T:.5f}")

    with StopWatch("simulate train"):
        train_sim = simulate_heston_with_var_swap(
            HESTON, N_TRAIN, N_STEPS, T, seed=SEED_TRAIN, cache_dir=PATHS
        )
    with StopWatch("simulate test"):
        test_sim = simulate_heston_with_var_swap(
            HESTON, N_TEST, N_STEPS, T, seed=SEED_TEST, cache_dir=PATHS
        )

    # ---- features / prices / payoff: simpler variant uses I_k = (logS, V) ----
    feat_train, price_train, payoff_train = setup_call_features_and_prices(
        train_sim, K, feature_kind="logS_V", include_var_swap=True
    )
    feat_test, price_test, payoff_test = setup_call_features_and_prices(
        test_sim, K, feature_kind="logS_V", include_var_swap=True
    )
    print(f"  ATM call MC price q ≈ {np.mean(payoff_test):.4f}")

    feat_train_t = to_tensor(feat_train)
    feat_test_t = to_tensor(feat_test)
    price_train_t = to_tensor(price_train)
    price_test_t = to_tensor(price_test)
    payoff_train_t = to_tensor(payoff_train)
    payoff_test_t = to_tensor(payoff_test)

    # ----------------------------- train two networks -------------------------

    def train_strategy(
        variant: str, n_epochs: int, lr: float
    ) -> tuple[HedgingStrategy, CVaR, dict]:
        torch.manual_seed(0)
        strategy = HedgingStrategy(
            n_steps=N_STEPS,
            feature_dim=2,
            d=2,
            variant=variant,
            normalisation="batch",
        )
        risk = CVaR(alpha=ALPHA_CVAR)
        cost = NoCost()
        cfg = TrainConfig(
            n_epochs=n_epochs,
            batch_size=BATCH,
            lr=lr,
            device=DEVICE,
            seed=0,
            progress=False,
            log_every=5,
        )
        trainer = Trainer(strategy, risk, cost, cfg)
        with StopWatch(f"train {variant}"):
            history = trainer.fit(feat_train_t, price_train_t, payoff_train_t)
        return strategy, risk, history

    simpler_strategy, simpler_cvar, simpler_hist = train_strategy(
        "simpler", EPOCHS_SIMPLER, LR_SIMPLER,
    )
    recurrent_strategy, recurrent_cvar, recurrent_hist = train_strategy(
        "semi_recurrent", EPOCHS_RECURRENT, LR_RECURRENT,
    )

    # ------------------------------ out-of-sample -----------------------------

    evaluator = Evaluator(device=DEVICE)
    cost_no = NoCost()

    rep_simpler = evaluator.evaluate(
        simpler_strategy,
        feat_test_t,
        price_test_t,
        payoff_test_t,
        cost_no,
        risk_measure=simpler_cvar,
    )
    rep_rec = evaluator.evaluate(
        recurrent_strategy,
        feat_test_t,
        price_test_t,
        payoff_test_t,
        cost_no,
        risk_measure=recurrent_cvar,
    )

    p0_simpler = rep_simpler.summary["risk"]
    p0_recurrent = rep_rec.summary["risk"]
    print(f"  Indifference price (simpler)        p_0^theta = {p0_simpler:.4f}")
    print(f"  Indifference price (semi-recurrent) p_0^theta = {p0_recurrent:.4f}")

    # ------------------- model-hedge benchmark via Heston Fourier --------------
    # The Fourier delta is expensive: we evaluate it on a smaller subset of test
    # paths.  The histogram shape remains representative.
    with StopWatch(f"compute Heston model hedge on {N_MODEL_HEDGE} test paths"):
        idx = np.arange(N_MODEL_HEDGE)
        S1_sub = test_sim["S1"][idx]
        V_sub = test_sim["V"][idx]
        S2_sub = test_sim["S2"][idx]
        payoff_sub = payoff_test[idx]
        model_hedge = HestonModelHedge(HESTON, K=K, T=T)
        d1_full, dv_full = model_hedge.deltas(
            test_sim["t"][:-1], S1_sub[:, :-1], V_sub[:, :-1]
        )
        dL_dv = model_hedge.variance_swap_dvariance(test_sim["t"][:-1])
        d2_full = dv_full / dL_dv[None, :]

    model_holdings = np.stack([d1_full, d2_full], axis=-1)  # (N_sub, n, 2)
    prices_sub = np.stack([S1_sub, S2_sub], axis=-1)
    s_diff_sub = prices_sub[:, 1:, :] - prices_sub[:, :-1, :]
    model_gains = (model_holdings * s_diff_sub).sum(axis=(1, 2))
    model_pnl_at_q = -payoff_sub + float(np.mean(payoff_test)) + model_gains

    # Deep hedges: centre at the indifference price for comparison with Fig. 2,
    # and centre at q to display the residual under risk-neutral pricing.
    q_value = float(np.mean(payoff_test))
    deep_pnl_at_p0 = rep_simpler.pnl + p0_simpler           # = -Z + p_0 + gains
    deep_pnl_at_q_simpler = rep_simpler.pnl + q_value
    deep_pnl_at_q_recurrent = rep_rec.pnl + q_value

    # ------------------------------- figures ----------------------------------

    # Figure 2 — histogram model hedge vs CVaR-optimised deep hedge (simpler)
    plot_hedging_error_histogram(
        {
            "0.5-CVaR (deep)": deep_pnl_at_q_simpler.numpy(),
            "Model hedge": model_pnl_at_q,
        },
        title=f"Section 5.2 — Heston, no costs, CVaR_alpha={ALPHA_CVAR}",
        out_path=FIGS / "fig_5_2_pnl_hist_model_vs_deep.png",
        bins=80,
        xlim=(-3.0, 3.0),
        annotate={
            "Mean (deep)": f"{rep_simpler.summary['mean']:+.4f}",
            "Mean (model)": f"{float(np.mean(model_pnl_at_q)):+.4f}",
            "p_0^theta": f"{p0_simpler:.4f}",
            "q (BS price)": f"{q_value:.4f}",
        },
    )

    # Figure 4 — recurrent vs simpler (both deep), no costs
    plot_hedging_error_histogram(
        {
            "recurrent": deep_pnl_at_q_recurrent.numpy(),
            "simpler": deep_pnl_at_q_simpler.numpy(),
        },
        title="Section 5.2 — Recurrent vs simpler (no costs)",
        out_path=FIGS / "fig_5_2_pnl_hist_recurrent_vs_simpler.png",
        bins=80,
        xlim=(-3.0, 3.0),
    )

    # Figure 3 — delta surface comparison at k = 15
    with StopWatch("compute delta surfaces (k=15)"):
        s_grid = torch.linspace(95.0, 103.0, 25)
        v_grid = torch.linspace(0.03, 0.13, 25)

        def build_feature(s_flat, v_flat):
            return torch.stack([torch.log(s_flat), v_flat], dim=-1)

        net_delta = evaluator.delta_surface(
            simpler_strategy, k=15, s_grid=s_grid, v_grid=v_grid,
            feature_builder=build_feature,
        )

        SS, VV = np.meshgrid(s_grid.numpy(), v_grid.numpy(), indexing="ij")
        from deep_hedging.benchmarks import heston_call_delta_spot
        from deep_hedging.benchmarks.heston_fourier import HestonFourierParams
        fparams = HestonFourierParams(
            alpha=HESTON.alpha, b=HESTON.b, sigma=HESTON.sigma, rho=HESTON.rho
        )
        tau = T - test_sim["t"][15]
        model_delta_grid = heston_call_delta_spot(SS, VV, K, float(tau), fparams)

        # Plot (network delta, model delta, difference) for the spot component
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), subplot_kw={"projection": "3d"})
        for ax, data, title in zip(
            axes,
            [net_delta[..., 0].numpy(), model_delta_grid, net_delta[..., 0].numpy() - model_delta_grid],
            ["Network delta (spot)", "Model delta (spot)", "Difference"],
        ):
            ax.plot_surface(SS, VV, data, cmap="coolwarm", alpha=0.9)
            ax.set_xlabel("S")
            ax.set_ylabel("V")
            ax.set_title(title)
        fig.suptitle("Section 5.2 — Delta surfaces at k=15")
        fig.tight_layout()
        fig.savefig(FIGS / "fig_5_2_delta_surface.png", dpi=150)
        plt.close(fig)

    # Training-loss curve
    fig, ax = plt.subplots(figsize=(6.5, 3.5))
    ax.plot(simpler_hist["loss"], label="simpler")
    ax.plot(recurrent_hist["loss"], label="semi-recurrent")
    ax.set_xlabel("epoch")
    ax.set_ylabel("training loss (CVaR estimate)")
    ax.set_title("Section 5.2 — Training curves")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "fig_5_2_training_loss.png", dpi=150)
    plt.close(fig)

    # ------------------------------ tables ------------------------------------
    table = {
        "section": "5.2",
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "n_steps": N_STEPS,
        "T": T,
        "alpha_cvar": ALPHA_CVAR,
        "q_mc": q_value,
        "p0_simpler": p0_simpler,
        "p0_recurrent": p0_recurrent,
        "mean_pnl_deep_simpler": rep_simpler.summary["mean"],
        "mean_pnl_deep_recurrent": rep_rec.summary["mean"],
        "mean_pnl_model": float(np.mean(model_pnl_at_q)),
        "cvar_alpha_simpler": rep_simpler.summary[f"cvar_{ALPHA_CVAR:.2f}"],
        "cvar_alpha_recurrent": rep_rec.summary[f"cvar_{ALPHA_CVAR:.2f}"],
        "mse_simpler": rep_simpler.summary["mse"],
        "mse_recurrent": rep_rec.summary["mse"],
        "epochs_simpler": EPOCHS_SIMPLER,
        "epochs_recurrent": EPOCHS_RECURRENT,
        "batch": BATCH,
        "lr_simpler": LR_SIMPLER,
        "lr_recurrent": LR_RECURRENT,
    }
    save_table(TABLES / "exp_5_2.json", table)
    print("Section 5.2 done.")
    return table


if __name__ == "__main__":
    table = run()
    for k, v in table.items():
        print(f"  {k}: {v}")
