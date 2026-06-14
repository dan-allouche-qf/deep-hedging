"""Extension 3 — Wang-transform / distortion risk measures.

We extend the article's CVaR/entropic risk preferences with the Wang
transform, a classical distortion risk measure used in insurance pricing
(Wang 1996, 2000).  For an asset position X with empirical CDF F_X, the Wang
transform with parameter lambda > 0 is

    eta(u) := Phi(Phi^{-1}(u) + lambda),

a concave distortion that overweights the lower (loss) tail.  The associated
spectral risk measure

    rho_lambda(X) = - int_0^1 eta'(u) F_X^{-1}(u) du

is convex, monotone and cash-invariant.

We compare:
    - 0.5-CVaR (baseline),
    - 0.99-CVaR,
    - Wang transform with lambda in {0.5, 1.0, 1.5},

for the same Heston / no-cost / call setup as Section 5.2.  The metrics are
the realised P&L mean, standard deviation, and CVaR at multiple levels.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_hedging.costs import NoCost
from deep_hedging.markets import HestonParams
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import CVaR, WangTransformRisk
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
N_TRAIN = 1_000_000
N_TEST = 100_000
EPOCHS = 40
# Spectral risk requires the full batch when sorting; we use full-batch GD here
BATCH = 2048
LR = 5e-3
DEVICE = "cpu"


def train_with_risk(risk, feat_t, price_t, payoff_t, cost, label, seed):
    torch.manual_seed(seed)
    strat = HedgingStrategy(
        n_steps=N_STEPS, feature_dim=2, d=2,
        variant="simpler", normalisation="batch",
    )
    cfg = TrainConfig(
        n_epochs=EPOCHS, batch_size=BATCH, lr=LR, device=DEVICE,
        seed=seed, progress=False, log_every=5,
    )
    trainer = Trainer(strat, risk, cost, cfg)
    with StopWatch(f"train {label}"):
        trainer.fit(feat_t, price_t, payoff_t)
    return strat, risk


def run() -> dict:
    ensure_dirs()
    with StopWatch("simulate Heston paths"):
        train_sim = simulate_heston_with_var_swap(HESTON, N_TRAIN, N_STEPS, T, seed=601, cache_dir=PATHS)
        test_sim = simulate_heston_with_var_swap(HESTON, N_TEST, N_STEPS, T, seed=602, cache_dir=PATHS)
    feat_train, price_train, payoff_train = setup_call_features_and_prices(train_sim, K)
    feat_test, price_test, payoff_test = setup_call_features_and_prices(test_sim, K)
    feat_train_t = to_tensor(feat_train); price_train_t = to_tensor(price_train); payoff_train_t = to_tensor(payoff_train)
    feat_test_t = to_tensor(feat_test); price_test_t = to_tensor(price_test); payoff_test_t = to_tensor(payoff_test)
    cost = NoCost()
    eval_ = Evaluator(device=DEVICE)

    configs: list[tuple[str, torch.nn.Module]] = [
        ("CVaR_0.50", CVaR(alpha=0.5)),
        ("CVaR_0.99", CVaR(alpha=0.99)),
        ("Wang_0.5", WangTransformRisk(lam=0.5)),
        ("Wang_1.0", WangTransformRisk(lam=1.0)),
        ("Wang_1.5", WangTransformRisk(lam=1.5)),
    ]
    rows: list[dict] = []
    pnls: dict[str, np.ndarray] = {}
    for i, (label, risk) in enumerate(configs):
        strat, risk_trained = train_with_risk(
            risk, feat_train_t, price_train_t, payoff_train_t, cost, label, seed=500 + i
        )
        rep = eval_.evaluate(strat, feat_test_t, price_test_t, payoff_test_t,
                             cost, risk_measure=risk_trained)
        pnls[label] = rep.pnl.numpy()
        rows.append({
            "label": label,
            "p0": rep.summary["risk"],
            "mean_pnl": rep.summary["mean"],
            "std_pnl": rep.summary["std"],
            "cvar_0.50": rep.summary["cvar_0.50"],
            "cvar_0.95": rep.summary["cvar_0.95"],
            "cvar_0.99": rep.summary["cvar_0.99"],
            "mse": rep.summary["mse"],
        })
        print(f"  [{label}] p_0^theta={rep.summary['risk']:.4f}, CVaR_0.99={rep.summary['cvar_0.99']:.4f}")

    # P&L histograms centred at p_0^theta
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for r, label in zip(rows, pnls.keys()):
        x = pnls[label] + r["p0"]
        ax.hist(x, bins=100, alpha=0.4, label=label)
    ax.set_xlim(-3.0, 3.0)
    ax.set_xlabel(r"terminal hedging error")
    ax.set_ylabel("count")
    ax.set_title("Extension 3 — risk-preference comparison (no costs)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ext_3_spectral_risk.png", dpi=150)
    plt.close(fig)

    save_table(TABLES / "ext_3_spectral.json", {"rows": rows})
    return {"rows": rows}


if __name__ == "__main__":
    run()
