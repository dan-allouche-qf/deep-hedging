"""Multi-seed run of Extension 3 (Wang-transform / spectral risk).

Reruns the Wang_1.0 risk measure across five seeds to quantify run-to-run
variability of the Wang-transform indifference price (the natural
benchmark point between 0.5- and 0.99-CVaR).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_hedging.costs import NoCost
from deep_hedging.markets import HestonParams
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import WangTransformRisk
from deep_hedging.training import Evaluator, TrainConfig, Trainer

from _common import (
    PATHS, TABLES, ensure_dirs,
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
BATCH = 2048
LR = 5e-3
LAMBDA = 1.0
SEEDS = [1, 7, 42, 101, 2026]


def run() -> dict:
    ensure_dirs()
    print(f"ext3 multi-seed (Wang lambda={LAMBDA}): {len(SEEDS)} seeds")
    with StopWatch("simulate Heston paths"):
        train_sim = simulate_heston_with_var_swap(HESTON, N_TRAIN, N_STEPS, T, seed=601, cache_dir=PATHS)
        test_sim = simulate_heston_with_var_swap(HESTON, N_TEST, N_STEPS, T, seed=602, cache_dir=PATHS)
    feat_tr, price_tr, payoff_tr = setup_call_features_and_prices(train_sim, K)
    feat_te, price_te, payoff_te = setup_call_features_and_prices(test_sim, K)
    ft = to_tensor(feat_tr); pt = to_tensor(price_tr); zt = to_tensor(payoff_tr)
    fe = to_tensor(feat_te); pe = to_tensor(price_te); ze = to_tensor(payoff_te)
    cost = NoCost()
    evaluator = Evaluator(device="cpu")

    runs = []
    for s in SEEDS:
        torch.manual_seed(s)
        strat = HedgingStrategy(
            n_steps=N_STEPS, feature_dim=2, d=2,
            variant="simpler", normalisation="batch",
        )
        risk = WangTransformRisk(lam=LAMBDA)
        cfg = TrainConfig(n_epochs=EPOCHS, batch_size=BATCH, lr=LR, device="cpu",
                          seed=s, progress=False, log_every=0)
        with StopWatch(f"  seed {s}"):
            Trainer(strat, risk, cost, cfg).fit(ft, pt, zt)
        rep = evaluator.evaluate(strat, fe, pe, ze, cost, risk_measure=risk)
        runs.append({
            "seed": s, "p0": rep.summary["risk"], "cvar_0.99": rep.summary["cvar_0.99"],
        })
        print(f"  seed={s}: p_0^theta = {rep.summary['risk']:.4f}")

    p0s = np.array([r["p0"] for r in runs])
    summary = {
        "section": "ext3 multi-seed (Wang lambda=1.0)",
        "lambda": LAMBDA, "seeds": SEEDS, "runs": runs,
        "p0_mean": float(p0s.mean()),
        "p0_std": float(p0s.std(ddof=1)),
    }
    (TABLES / "ext_3_multiseed.json").write_text(json.dumps(summary, indent=2))
    print(f"\np_0^theta (Wang lambda=1) = {summary['p0_mean']:.4f} ± {summary['p0_std']:.4f}")
    return summary


if __name__ == "__main__":
    run()
