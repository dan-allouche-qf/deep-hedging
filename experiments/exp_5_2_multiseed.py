"""Multi-seed run of Section 5.2 (simpler architecture).

Reruns the Heston / no-cost / 0.5-CVaR experiment with three different
training seeds, collects ``p_0`` and reports mean ± standard deviation.
This quantifies the run-to-run stability of the deep-hedge indifference
price at our training scale.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from deep_hedging.costs import NoCost
from deep_hedging.markets import HestonParams
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import CVaR
from deep_hedging.training import Evaluator, TrainConfig, Trainer

from _common import (
    ensure_dirs,
    PATHS,
    TABLES,
    setup_call_features_and_prices,
    simulate_heston_with_var_swap,
    StopWatch,
    to_tensor,
)


HESTON = HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
K = 100.0
T = 30.0 / 365.0
N_STEPS = 30
N_TRAIN = 3_000_000   # article-scale push
N_TEST = 500_000
ALPHA_CVAR = 0.5
EPOCHS = 25
BATCH = 1024
LR = 5e-3
SEEDS = [1, 7, 42, 101, 2026]


def run() -> dict:
    ensure_dirs()
    with StopWatch("simulate train/test once"):
        train_sim = simulate_heston_with_var_swap(HESTON, N_TRAIN, N_STEPS, T, seed=1, cache_dir=PATHS)
        test_sim = simulate_heston_with_var_swap(HESTON, N_TEST, N_STEPS, T, seed=2, cache_dir=PATHS)

    feat_tr, price_tr, payoff_tr = setup_call_features_and_prices(train_sim, K)
    feat_te, price_te, payoff_te = setup_call_features_and_prices(test_sim, K)
    ft = to_tensor(feat_tr); pt = to_tensor(price_tr); zt = to_tensor(payoff_tr)
    fe = to_tensor(feat_te); pe = to_tensor(price_te); ze = to_tensor(payoff_te)
    q_value = float(np.mean(payoff_te))

    runs = []
    evaluator = Evaluator(device="cpu")
    for s in SEEDS:
        torch.manual_seed(s)
        strat = HedgingStrategy(
            n_steps=N_STEPS, feature_dim=2, d=2, variant="simpler", normalisation="batch",
        )
        risk = CVaR(alpha=ALPHA_CVAR)
        cfg = TrainConfig(n_epochs=EPOCHS, batch_size=BATCH, lr=LR, device="cpu",
                          seed=s, progress=False, log_every=0)
        with StopWatch(f"  seed {s}"):
            Trainer(strat, risk, NoCost(), cfg).fit(ft, pt, zt)
        rep = evaluator.evaluate(strat, fe, pe, ze, NoCost(), risk_measure=risk)
        runs.append({
            "seed": s,
            "p0": rep.summary["risk"],
            "cvar_0.50": rep.summary["cvar_0.50"],
            "mse": rep.summary["mse"],
        })
        print(f"  seed={s}: p_0^theta={rep.summary['risk']:.4f}")

    p0s = np.array([r["p0"] for r in runs])
    summary = {
        "section": "5.2 multi-seed",
        "q_mc": q_value,
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "epochs": EPOCHS,
        "seeds": SEEDS,
        "runs": runs,
        "p0_mean": float(p0s.mean()),
        "p0_std": float(p0s.std(ddof=1)),
        "p0_min": float(p0s.min()),
        "p0_max": float(p0s.max()),
    }
    (TABLES / "exp_5_2_multiseed.json").write_text(json.dumps(summary, indent=2))
    print(f"\nMulti-seed summary: p_0^theta = {summary['p0_mean']:.4f} ± {summary['p0_std']:.4f}")
    return summary


if __name__ == "__main__":
    run()
