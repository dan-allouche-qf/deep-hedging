"""Multi-seed run of the FRICTIONLESS alpha = 0.99 experiment.

This is the experiment the article's p_0^theta = 3.49 actually refers
to: Section 5.2 of Buehler et al. (2019), text p.1285 -- alpha = 0.99
CVaR *without* transaction costs.  (The with-cost alpha = 0.99 prices
live in the typeset table inside the article's Figure 5 and are
reproduced by exp_5_3_transaction_costs*.py.)

Statistical protocol: independent TRAINING paths per seed (train seed
= 1000 + s), one common cached test set (seed = 2, shared with the 5.2
runs) so that cross-seed comparisons are paired.  Full P&L vectors are
stored under results/tables/pnl/ for bootstrap confidence intervals.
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
N_TRAIN = 1_500_000
N_TEST = 500_000
ALPHA_CVAR = 0.99
EPOCHS = 40
BATCH = 1024
LR = 5e-3
SEEDS = [1, 7, 42, 101, 2026]
ARCHS = ("simpler", "semi_recurrent")

PNL_DIR = TABLES / "pnl"
JPATH = TABLES / "exp_5_2_alpha099_multiseed.json"


def run() -> dict:
    ensure_dirs()
    PNL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"5.2 alpha=0.99 NO-COST multi-seed: {len(SEEDS)} seeds x {ARCHS}")

    with StopWatch("simulate common test set"):
        test_sim = simulate_heston_with_var_swap(
            HESTON, N_TEST, N_STEPS, T, seed=2, cache_dir=PATHS,
        )
    feat_te, price_te, payoff_te = setup_call_features_and_prices(test_sim, K)
    fe = to_tensor(feat_te); pe = to_tensor(price_te); ze = to_tensor(payoff_te)
    q_value = float(np.mean(payoff_te))

    runs_by_arch: dict[str, list] = {a: [] for a in ARCHS}
    if JPATH.exists():
        try:
            prev = json.loads(JPATH.read_text()).get("runs_by_arch", {})
            for a in ARCHS:
                runs_by_arch[a] = prev.get(a, [])
        except Exception:
            pass

    def write_summary() -> dict:
        summary: dict = {
            "section": "5.2 alpha=0.99 no-cost multi-seed",
            "q_mc": q_value,
            "n_train": N_TRAIN,
            "n_test": N_TEST,
            "epochs": EPOCHS,
            "batch": BATCH,
            "lr": LR,
            "seeds": SEEDS,
            "paths_policy": "independent train paths per seed (1000+s); common test (seed=2)",
            "runs_by_arch": runs_by_arch,
        }
        for arch, runs in runs_by_arch.items():
            if not runs:
                continue
            p0s = np.array([r["p0"] for r in runs])
            key = "simpler" if arch == "simpler" else "semi_recurrent"
            summary[key] = {
                "p0_mean": float(p0s.mean()),
                "p0_std": float(p0s.std(ddof=1)) if len(p0s) > 1 else 0.0,
                "p0_min": float(p0s.min()),
                "p0_max": float(p0s.max()),
                "n_runs": len(runs),
            }
        JPATH.write_text(json.dumps(summary, indent=2))
        return summary

    evaluator = Evaluator(device="cpu")
    for s in SEEDS:
        done = {a: {r["seed"] for r in runs_by_arch[a]} for a in ARCHS}
        if all(s in done[a] for a in ARCHS):
            print(f"[seed {s}] resumed (skipped)")
            continue
        with StopWatch(f"[seed {s}] simulate independent train paths"):
            train_sim = simulate_heston_with_var_swap(
                HESTON, N_TRAIN, N_STEPS, T, seed=1000 + s, cache_dir=None,
            )
        feat_tr, price_tr, payoff_tr = setup_call_features_and_prices(train_sim, K)
        ft = to_tensor(feat_tr); pt = to_tensor(price_tr); zt = to_tensor(payoff_tr)
        del train_sim, feat_tr, price_tr, payoff_tr

        for arch in ARCHS:
            if s in done[arch]:
                print(f"  {arch}: resumed (skipped)")
                continue
            torch.manual_seed(s)
            strat = HedgingStrategy(
                n_steps=N_STEPS, feature_dim=2, d=2,
                variant=arch, normalisation="batch",
            )
            risk = CVaR(alpha=ALPHA_CVAR)
            cfg = TrainConfig(n_epochs=EPOCHS, batch_size=BATCH, lr=LR,
                              device="cpu", seed=s, progress=False, log_every=0)
            with StopWatch(f"  train {arch} (seed {s})"):
                Trainer(strat, risk, NoCost(), cfg).fit(ft, pt, zt)
            rep = evaluator.evaluate(strat, fe, pe, ze, NoCost(), risk_measure=risk)
            np.savez_compressed(
                PNL_DIR / f"exp_5_2_alpha099_{arch}_seed{s}.npz",
                pnl=rep.pnl.numpy(),
            )
            runs_by_arch[arch].append({
                "seed": s,
                "p0": rep.summary["risk"],
                "cvar_0.99": rep.summary["cvar_0.99"],
                "mse": rep.summary["mse"],
            })
            print(f"  {arch:15s}: p_0^theta = {rep.summary['risk']:.4f}")
            write_summary()  # durable per-arch checkpoint

    summary = write_summary()
    print()
    for arch in ARCHS:
        key = "simpler" if arch == "simpler" else "semi_recurrent"
        if key in summary:
            a = summary[key]
            print(f"  {arch:15s}: p0 = {a['p0_mean']:.4f} ± {a['p0_std']:.4f}"
                  f"   (article, no cost: 3.49)")
    return summary


if __name__ == "__main__":
    run()
