"""Section 5.3a, attempt B (v3) — one more *gentle* schedule probe.

v2's aggressive recipe (batch 8192, hard phase jumps) DIVERGED (p0=48.9). This
tests whether a *gradual* alpha ramp with a moderate batch and a gently
decaying learning rate can beat the stable baseline (~4.85) toward 3.49:
  - recipe 'gentle_anneal': alpha 0.5 -> 0.7 -> 0.85 -> 0.99 in four phases,
    batch 2048, lr 5e-4 -> 3e-4 -> 1e-4, grad-clip 1.0.
  - recipe 'long_finetune': baseline 0.5 warm-start, then a single patient
    0.99 fine-tune of 250 epochs at low lr (3e-4), batch 2048, grad-clip 0.5.

RESUMABLE (per recipe). Output: results/tables/rootcause_5_3a_v3.json
"""
from __future__ import annotations

import json

import numpy as np
import torch

from deep_hedging.costs import NoCost, ProportionalCost
from deep_hedging.markets import HestonParams
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import CVaR
from deep_hedging.training import Trainer, TrainConfig, Evaluator

from _common import (
    ensure_dirs, PATHS, TABLES, save_table, StopWatch, to_tensor,
    setup_call_features_and_prices, simulate_heston_with_var_swap,
)

HESTON = HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
K = 100.0
T = 30.0 / 365.0
N_STEPS = 30
N_TRAIN = 500_000
N_TEST = 200_000
EPS = 0.01
DEVICE = "cpu"
JPATH = TABLES / "rootcause_5_3a_v3.json"


def _fit(strat, args, alpha, cost, epochs, lr, batch, gc, seed):
    risk = CVaR(alpha=alpha)
    cfg = TrainConfig(n_epochs=epochs, batch_size=batch, lr=lr, device=DEVICE,
                      seed=seed, progress=False, log_every=40, grad_clip=gc)
    Trainer(strat, risk, cost, cfg).fit(*args)
    return risk


def recipe_gentle_anneal(args):
    torch.manual_seed(0)
    strat = HedgingStrategy(N_STEPS, feature_dim=2, d=2, variant="simpler")
    cost = ProportionalCost(epsilon=EPS)
    _fit(strat, args, 0.5, NoCost(), 60, 5e-3, 1024, 1.0, 0)
    _fit(strat, args, 0.70, cost, 60, 5e-4, 2048, 1.0, 1)
    _fit(strat, args, 0.85, cost, 80, 3e-4, 2048, 1.0, 2)
    final = _fit(strat, args, 0.99, cost, 150, 1e-4, 2048, 1.0, 3)
    return strat, final, cost


def recipe_long_finetune(args):
    torch.manual_seed(0)
    strat = HedgingStrategy(N_STEPS, feature_dim=2, d=2, variant="simpler")
    cost = ProportionalCost(epsilon=EPS)
    _fit(strat, args, 0.5, NoCost(), 60, 5e-3, 1024, 0.3, 0)
    final = _fit(strat, args, 0.99, cost, 250, 3e-4, 2048, 0.5, 1)
    return strat, final, cost


RECIPES = {"gentle_anneal": recipe_gentle_anneal, "long_finetune": recipe_long_finetune}


def _load():
    if JPATH.exists():
        try:
            return json.loads(JPATH.read_text())
        except Exception:
            return {}
    return {}


def run():
    ensure_dirs()
    with StopWatch("simulate"):
        tr = simulate_heston_with_var_swap(HESTON, N_TRAIN, N_STEPS, T, seed=11, cache_dir=PATHS)
        te = simulate_heston_with_var_swap(HESTON, N_TEST, N_STEPS, T, seed=12, cache_dir=PATHS)
    feat_tr, price_tr, pay_tr = setup_call_features_and_prices(tr, K, feature_kind="logS_V", include_var_swap=True)
    feat_te, price_te, pay_te = setup_call_features_and_prices(te, K, feature_kind="logS_V", include_var_swap=True)
    args = [to_tensor(x) for x in (feat_tr, price_tr, pay_tr)]
    argte = [to_tensor(x) for x in (feat_te, price_te, pay_te)]
    evaluator = Evaluator(device=DEVICE)

    out = _load()
    out.update({"section": "5.3a attempt B v3 (gentle schedules)", "n_train": N_TRAIN,
                "eps": EPS, "article_target_p0": 3.49})
    results = out.get("results", {})
    for name, fn in RECIPES.items():
        if name in results:
            print(f"{name}: resumed p0={results[name]['p0_cvar99']:.4f} (skip)", flush=True)
            continue
        with StopWatch(f"recipe {name}"):
            strat, final_risk, cost = fn(args)
            rep = evaluator.evaluate(strat, *argte, cost, risk_measure=final_risk)
        results[name] = {"p0_cvar99": rep.summary["risk"], "cvar99": rep.summary["cvar_0.99"],
                         "mean_pnl": rep.summary["mean"]}
        print(f"{name}: p0={results[name]['p0_cvar99']:.4f} (target 3.49)", flush=True)
        out["results"] = results
        save_table(JPATH, out)

    print("\nSummary (target 3.49):", flush=True)
    for k, v in results.items():
        print(f"  {k:16s} {v['p0_cvar99']:.4f}", flush=True)
    return out


if __name__ == "__main__":
    run()
