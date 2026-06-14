"""Extension 2 — Hyperparameter sensitivity.

Grid-search over learning rate and hidden width for the simpler architecture
in the Section-5.2 setup (Heston, no costs, 0.5-CVaR).  Reports final OOS risk
on a test set of fixed paths.
"""
from __future__ import annotations

import sys
from pathlib import Path
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_hedging.costs import NoCost
from deep_hedging.markets import HestonParams
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import CVaR
from deep_hedging.training import Evaluator, TrainConfig, Trainer

from _common import (
    ensure_dirs, FIGS, TABLES, PATHS, save_table,
    setup_call_features_and_prices, simulate_heston_with_var_swap,
    StopWatch, to_tensor,
)


HESTON = HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
K = 100.0
T = 30.0 / 365.0
N_STEPS = 30
N_TRAIN = 500_000
N_TEST = 80_000
EPOCHS = 40
BATCH = 1024
DEVICE = "cpu"

LRS = [1e-4, 5e-4, 1e-3, 5e-3, 1e-2]
HIDDENS = [7, 17, 32, 64]      # corresponds to d+5, d+15, d+30, d+62 for d=2


def run() -> dict:
    ensure_dirs()
    with StopWatch("simulate Heston paths"):
        train_sim = simulate_heston_with_var_swap(
            HESTON, N_TRAIN, N_STEPS, T, seed=801, cache_dir=PATHS
        )
        test_sim = simulate_heston_with_var_swap(
            HESTON, N_TEST, N_STEPS, T, seed=802, cache_dir=PATHS
        )
    feat_train, price_train, payoff_train = setup_call_features_and_prices(train_sim, K)
    feat_test, price_test, payoff_test = setup_call_features_and_prices(test_sim, K)
    feat_train_t = to_tensor(feat_train); price_train_t = to_tensor(price_train); payoff_train_t = to_tensor(payoff_train)
    feat_test_t = to_tensor(feat_test); price_test_t = to_tensor(price_test); payoff_test_t = to_tensor(payoff_test)
    cost = NoCost()
    eval_ = Evaluator(device=DEVICE)

    import json as _json
    jpath = TABLES / "ext_2_hyperparams.json"
    grid: list[dict] = []
    if jpath.exists():
        try:
            grid = _json.loads(jpath.read_text()).get("grid", [])
        except Exception:
            grid = []
    done = {(r["lr"], r["hidden"]) for r in grid}
    matrix = np.full((len(LRS), len(HIDDENS)), np.nan)
    for r in grid:
        try:
            matrix[LRS.index(r["lr"]), HIDDENS.index(r["hidden"])] = r["p0"]
        except ValueError:
            pass

    def _save():
        save_table(jpath, {"grid": grid, "lrs": LRS, "hiddens": HIDDENS,
                           "p0_matrix": matrix.tolist(), "n_train": N_TRAIN,
                           "n_test": N_TEST, "epochs": EPOCHS})

    for i, lr in enumerate(LRS):
        for j, hidden in enumerate(HIDDENS):
            if (lr, hidden) in done:
                continue
            torch.manual_seed(0)
            strat = HedgingStrategy(
                n_steps=N_STEPS, feature_dim=2, d=2,
                hidden_dims=(hidden, hidden),
                variant="simpler", normalisation="batch",
            )
            risk = CVaR(alpha=0.5)
            cfg = TrainConfig(
                n_epochs=EPOCHS, batch_size=BATCH, lr=lr, device=DEVICE,
                seed=0, progress=False, log_every=99,
            )
            with StopWatch(f"  lr={lr}, hidden={hidden}"):
                trainer = Trainer(strat, risk, cost, cfg)
                trainer.fit(feat_train_t, price_train_t, payoff_train_t)
            rep = eval_.evaluate(strat, feat_test_t, price_test_t, payoff_test_t,
                                 cost, risk_measure=risk)
            matrix[i, j] = rep.summary["risk"]
            grid.append({
                "lr": lr, "hidden": hidden,
                "p0": rep.summary["risk"],
                "mse": rep.summary["mse"],
                "cvar_0.5": rep.summary["cvar_0.50"],
            })
            _save()  # durable per-config checkpoint (survives sleep/kill)

    # Heatmap of p_0^theta
    fig, ax = plt.subplots(figsize=(6.5, 4))
    im = ax.imshow(matrix, aspect="auto", origin="lower", cmap="viridis")
    ax.set_xticks(range(len(HIDDENS)), [str(h) for h in HIDDENS])
    ax.set_yticks(range(len(LRS)), [f"{lr:g}" for lr in LRS])
    ax.set_xlabel("hidden width")
    ax.set_ylabel("learning rate")
    ax.set_title(r"Extension 2 — OOS $p_0^\theta$ vs (lr, hidden)")
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(j, i, f"{matrix[i, j]:.3f}", ha="center", va="center", color="white", fontsize=8)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ext_2_hyperparams.png", dpi=150)
    plt.close(fig)

    save_table(TABLES / "ext_2_hyperparams.json", {
        "grid": grid,
        "lrs": LRS, "hiddens": HIDDENS,
        "p0_matrix": matrix.tolist(),
        "n_train": N_TRAIN, "n_test": N_TEST, "epochs": EPOCHS,
    })
    return {"grid": grid, "p0_matrix": matrix.tolist()}


if __name__ == "__main__":
    run()
