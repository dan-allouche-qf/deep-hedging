"""Section 5.3a, attempt B — can a better optimisation schedule close the
0.99-CVaR price gap (ours ~4.8 vs the article's 3.49)?

v1 ruled out weight-sharing.  Here we attack the *optimisation* of the
tail-sensitive 0.99-CVaR objective, which is hard because a batch of 1024 holds
only ~10 tail samples.  Two untested levers:
  - alpha-annealing: ramp the CVaR level 0.5 -> 0.9 -> 0.99 in phases instead of
    a hard 0.5 -> 0.99 switch, so the tail is learned gradually;
  - large batch (up to 8192) at the 0.99 phase, giving ~80 tail samples per
    step for a far less noisy tail gradient; plus a decaying learning rate.

We compare the baseline schedule against the annealed/large-batch one.
RESUMABLE (per recipe).  Output: results/tables/rootcause_5_3a_v2.json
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
JPATH = TABLES / "rootcause_5_3a_v2.json"


def _fit(strat, args, alpha, cost, epochs, lr, batch, gc, seed):
    risk = CVaR(alpha=alpha)
    cfg = TrainConfig(n_epochs=epochs, batch_size=batch, lr=lr, device=DEVICE,
                      seed=seed, progress=False, log_every=40, grad_clip=gc)
    Trainer(strat, risk, cost, cfg).fit(*args)
    return risk


def recipe_baseline(args):
    """Hard 0.5 -> 0.99 switch, batch 1024 (reproduces v1 ~5.2-5.4)."""
    torch.manual_seed(0)
    strat = HedgingStrategy(N_STEPS, feature_dim=2, d=2, variant="simpler")
    cost = ProportionalCost(epsilon=EPS)
    _fit(strat, args, 0.5, NoCost(), 60, 5e-3, 1024, 0.3, 0)
    final = _fit(strat, args, 0.99, cost, 120, 5e-4, 1024, 0.3, 1)
    return strat, final, cost


def recipe_anneal(args):
    """alpha-annealing 0.5 -> 0.9 -> 0.99, growing batch, decaying LR."""
    torch.manual_seed(0)
    strat = HedgingStrategy(N_STEPS, feature_dim=2, d=2, variant="simpler")
    cost = ProportionalCost(epsilon=EPS)
    _fit(strat, args, 0.5, NoCost(), 60, 5e-3, 2048, 1.0, 0)   # frictionless warm-start
    _fit(strat, args, 0.9, cost, 100, 5e-4, 4096, 1.0, 1)      # intermediate tail + cost
    final = _fit(strat, args, 0.99, cost, 200, 2e-4, 8192, 1.0, 2)  # final tail, big batch
    return strat, final, cost


RECIPES = {"baseline": recipe_baseline, "anneal_bigbatch": recipe_anneal}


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
    out.update({"section": "5.3a attempt B", "n_train": N_TRAIN, "eps": EPS, "article_target_p0": 3.49})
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
        print(f"  {k:18s} {v['p0_cvar99']:.4f}", flush=True)
    return out


if __name__ == "__main__":
    run()
