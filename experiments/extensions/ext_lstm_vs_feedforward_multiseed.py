"""Multi-seed run of Extension 1 (LSTM/GRU vs semi-recurrent feed-forward).

Reruns the three architectures with five seeds each on the Heston /
eps=0.01 / 0.99-CVaR test bed and reports p_0^theta mean ± std per
architecture.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_hedging.costs import ProportionalCost
from deep_hedging.markets import HestonParams
from deep_hedging.networks import HedgingStrategy, RecurrentHedgingStrategy
from deep_hedging.risk_measures import CVaR
from deep_hedging.training import Evaluator, TrainConfig, Trainer

from _common import (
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
N_TRAIN = 1_000_000
N_TEST = 100_000
EPS = 0.01
EPOCHS = 40
BATCH = 1024
LR = 5e-3
SEEDS = [1, 7, 42, 101, 2026]


def train_one(strategy, ft, pt, zt, cost, seed):
    risk = CVaR(alpha=0.99)
    cfg = TrainConfig(n_epochs=EPOCHS, batch_size=BATCH, lr=LR, device="cpu",
                      seed=seed, progress=False, log_every=0)
    Trainer(strategy, risk, cost, cfg).fit(ft, pt, zt)
    return risk


def run() -> dict:
    ensure_dirs()
    print(f"ext1 multi-seed (LSTM/GRU/semi_rec): {len(SEEDS)} seeds")

    with StopWatch("simulate Heston paths"):
        train_sim = simulate_heston_with_var_swap(HESTON, N_TRAIN, N_STEPS, T, seed=701, cache_dir=PATHS)
        test_sim = simulate_heston_with_var_swap(HESTON, N_TEST, N_STEPS, T, seed=702, cache_dir=PATHS)

    feat_tr, price_tr, payoff_tr = setup_call_features_and_prices(train_sim, K)
    feat_te, price_te, payoff_te = setup_call_features_and_prices(test_sim, K)
    ft = to_tensor(feat_tr); pt = to_tensor(price_tr); zt = to_tensor(payoff_tr)
    fe = to_tensor(feat_te); pe = to_tensor(price_te); ze = to_tensor(payoff_te)
    cost = ProportionalCost(epsilon=EPS)
    evaluator = Evaluator(device="cpu")

    jpath = TABLES / "ext_1_multiseed.json"
    runs_by_arch: dict[str, list] = {"semi_recurrent": [], "lstm": [], "gru": []}
    if jpath.exists():
        try:
            runs_by_arch = json.loads(jpath.read_text()).get("runs_by_arch", runs_by_arch)
        except Exception:
            pass

    def done_seeds() -> set:
        sets = [set(r["seed"] for r in runs_by_arch[a]) for a in runs_by_arch if runs_by_arch[a]]
        return set.intersection(*sets) if len(sets) == len(runs_by_arch) else set()

    def write_summary() -> dict:
        summary = {"section": "ext1 multi-seed", "seeds": SEEDS,
                   "n_train": N_TRAIN, "epochs": EPOCHS, "runs_by_arch": runs_by_arch}
        for arch, runs in runs_by_arch.items():
            if not runs:
                continue
            p0s = np.array([r["p0"] for r in runs])
            cvars = np.array([r["cvar99"] for r in runs])
            summary[f"{arch}_p0_mean"] = float(p0s.mean())
            summary[f"{arch}_p0_std"] = float(p0s.std(ddof=1)) if len(p0s) > 1 else 0.0
            summary[f"{arch}_cvar99_mean"] = float(cvars.mean())
            summary[f"{arch}_cvar99_std"] = float(cvars.std(ddof=1)) if len(cvars) > 1 else 0.0
        jpath.write_text(json.dumps(summary, indent=2))
        return summary

    for s in SEEDS:
        if s in done_seeds():
            print(f"[seed {s}] resumed (skipped)")
            continue
        print(f"\n[seed {s}]")
        torch.manual_seed(s)
        strat_sr = HedgingStrategy(n_steps=N_STEPS, feature_dim=2, d=2, variant="semi_recurrent")
        risk = train_one(strat_sr, ft, pt, zt, cost, s)
        rep = evaluator.evaluate(strat_sr, fe, pe, ze, cost, risk_measure=risk)
        runs_by_arch["semi_recurrent"].append({"seed": s, "p0": rep.summary["risk"], "cvar99": rep.summary["cvar_0.99"]})
        print(f"  semi-rec: p0={rep.summary['risk']:.4f}")

        for cell in ("lstm", "gru"):
            torch.manual_seed(s)
            strat = RecurrentHedgingStrategy(
                n_steps=N_STEPS, feature_dim=2, d=2, hidden_size=32, cell_type=cell,
            )
            risk = train_one(strat, ft, pt, zt, cost, s + (1 if cell == "lstm" else 2))
            rep = evaluator.evaluate(strat, fe, pe, ze, cost, risk_measure=risk)
            runs_by_arch[cell].append({"seed": s, "p0": rep.summary["risk"], "cvar99": rep.summary["cvar_0.99"]})
            print(f"  {cell:8s}: p0={rep.summary['risk']:.4f}")
        write_summary()  # durable per-seed checkpoint (survives sleep/kill)

    summary = write_summary()
    print()
    for arch in runs_by_arch:
        if runs_by_arch[arch]:
            print(f"  {arch:18s}: p0 = {summary[f'{arch}_p0_mean']:.4f} ± {summary[f'{arch}_p0_std']:.4f}")
    return summary


if __name__ == "__main__":
    run()
