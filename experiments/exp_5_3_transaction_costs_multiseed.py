"""Multi-seed run of Section 5.3a (simpler architecture, alpha=0.99 CVaR).

Reruns the Heston / proportional-cost / 0.99-CVaR experiment with five
different training seeds and reports ``p_0^theta`` mean ± std for the
simpler architecture only.  This is the headline statistic that drives
the comparison table for Section 5.3a.

Statistical protocol (upgraded): independent TRAINING paths per seed
(sim seed = 1100 + s) and one common cached test set (sim seed = 12),
so the cross-seed standard deviation reflects training noise on
independent data rather than network-initialisation noise alone.  Full
P&L vectors are stored under results/tables/pnl/ for bootstrap CIs.
Per-seed resume via the output JSON.
"""
from __future__ import annotations

import json

import numpy as np
import torch

from deep_hedging.costs import NoCost, ProportionalCost
from deep_hedging.markets import HestonParams
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import CVaR
from deep_hedging.training import Evaluator, TrainConfig, Trainer

from _common import (
    MODELS,
    PATHS,
    TABLES,
    ensure_dirs,
    setup_call_features_and_prices,
    simulate_heston_with_var_swap,
    StopWatch,
    to_tensor,
)


HESTON = HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
K = 100.0
T = 30.0 / 365.0
N_STEPS = 30
N_TRAIN = 1_500_000   # per-seed; ~3h × 5 seeds at 100+200 epochs
N_TEST = 200_000
EPS = 0.01
PRETRAIN_EPOCHS = 100
FINETUNE_EPOCHS = 200
BATCH = 1024
LR_PRETRAIN = 5e-3
LR_FINETUNE = 5e-4
GRAD_CLIP = 0.3
SEEDS = [1, 7, 42, 101, 2026]

JPATH = TABLES / "exp_5_3a_multiseed.json"
PNL_DIR = TABLES / "pnl"


def run() -> dict:
    ensure_dirs()
    PNL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"5.3a multi-seed (simpler, alpha=0.99): {len(SEEDS)} seeds, N_train={N_TRAIN}")

    with StopWatch("simulate common test set"):
        test_sim = simulate_heston_with_var_swap(
            HESTON, N_TEST, N_STEPS, T, seed=12, cache_dir=PATHS
        )
    feat_te, price_te, payoff_te = setup_call_features_and_prices(test_sim, K)
    fe = to_tensor(feat_te); pe = to_tensor(price_te); ze = to_tensor(payoff_te)
    q_value = float(np.mean(payoff_te))
    print(f"  q (MC) = {q_value:.4f}")

    evaluator = Evaluator(device="cpu")
    cost_eps = ProportionalCost(epsilon=EPS)

    runs: list[dict] = []
    if JPATH.exists():
        try:
            prev = json.loads(JPATH.read_text())
            # only resume runs from the same (upgraded) protocol
            if prev.get("paths_policy", "").startswith("independent"):
                runs = prev.get("runs", [])
        except Exception:
            pass

    def write_summary() -> dict:
        p0s = np.array([r["p0"] for r in runs])
        summary = {
            "section": "5.3a multi-seed (simpler, alpha=0.99)",
            "q_mc": q_value,
            "n_train": N_TRAIN,
            "pretrain_epochs": PRETRAIN_EPOCHS,
            "finetune_epochs": FINETUNE_EPOCHS,
            "grad_clip": GRAD_CLIP,
            "seeds": SEEDS,
            "paths_policy": "independent train paths per seed (1100+s); common test (seed=12)",
            "runs": runs,
            "p0_mean": float(p0s.mean()) if len(p0s) else None,
            "p0_std": float(p0s.std(ddof=1)) if len(p0s) > 1 else None,
            "p0_median": float(np.median(p0s)) if len(p0s) else None,
            "p0_min": float(p0s.min()) if len(p0s) else None,
            "p0_max": float(p0s.max()) if len(p0s) else None,
        }
        JPATH.write_text(json.dumps(summary, indent=2))
        return summary

    for s in SEEDS:
        if s in {r["seed"] for r in runs}:
            print(f"[seed {s}] resumed (skipped)")
            continue
        with StopWatch(f"[seed {s}] simulate independent train paths"):
            train_sim = simulate_heston_with_var_swap(
                HESTON, N_TRAIN, N_STEPS, T, seed=1100 + s, cache_dir=None
            )
        feat_tr, price_tr, payoff_tr = setup_call_features_and_prices(train_sim, K)
        ft = to_tensor(feat_tr); pt = to_tensor(price_tr); zt = to_tensor(payoff_tr)
        del train_sim, feat_tr, price_tr, payoff_tr

        torch.manual_seed(s)
        strat = HedgingStrategy(
            n_steps=N_STEPS, feature_dim=2, d=2, variant="simpler", normalisation="batch",
        )
        # Warm-start
        cfg_warm = TrainConfig(
            n_epochs=PRETRAIN_EPOCHS, batch_size=BATCH, lr=LR_PRETRAIN,
            device="cpu", seed=s, progress=False, log_every=0, grad_clip=GRAD_CLIP,
        )
        with StopWatch(f"  seed {s} warm-start"):
            Trainer(strat, CVaR(alpha=0.5), NoCost(), cfg_warm).fit(ft, pt, zt)
        # Fine-tune at alpha=0.99 with cost
        risk_99 = CVaR(alpha=0.99)
        cfg_ft = TrainConfig(
            n_epochs=FINETUNE_EPOCHS, batch_size=BATCH, lr=LR_FINETUNE,
            device="cpu", seed=s + 1000, progress=False, log_every=0, grad_clip=GRAD_CLIP,
        )
        with StopWatch(f"  seed {s} fine-tune (alpha=0.99)"):
            Trainer(strat, risk_99, cost_eps, cfg_ft).fit(ft, pt, zt)
        rep = evaluator.evaluate(strat, fe, pe, ze, cost_eps, risk_measure=risk_99)
        torch.save({"strategy": strat.state_dict()},
                   MODELS / f"exp_5_3a_simpler_seed{s}.pt")
        np.savez_compressed(PNL_DIR / f"exp_5_3a_simpler_seed{s}.npz",
                            pnl=rep.pnl.numpy())
        runs.append({
            "seed": s,
            "p0": rep.summary["risk"],
            "cvar_0.99": rep.summary["cvar_0.99"],
            "mse": rep.summary["mse"],
        })
        print(f"  seed={s}: p_0^theta(0.99-CVaR) = {rep.summary['risk']:.4f}")
        write_summary()  # durable per-seed checkpoint

    summary = write_summary()
    print(f"\np_0^theta (0.99-CVaR, simpler) = {summary['p0_mean']:.4f} ± {summary['p0_std']:.4f}")
    return summary


if __name__ == "__main__":
    run()
