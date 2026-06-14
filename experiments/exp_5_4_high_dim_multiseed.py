"""Multi-seed run of Section 5.4 (single-Heston + 5-Heston, MSE objective).

Reruns the high-dimensional variance-optimal hedge with five seeds and
reports MSE_1, MSE_5, and the ratio MSE_5 / (5 * MSE_1) (decoupling
bound) as mean ± std.
"""
from __future__ import annotations

import json
import time

import numpy as np
import torch

from deep_hedging.costs import NoCost
from deep_hedging.markets import HestonParams, HestonSimulator, variance_swap_price
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import MeanVariance
from deep_hedging.training import Evaluator, TrainConfig, Trainer

from _common import TABLES, ensure_dirs, to_tensor


HESTON = HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
K = 100.0
T = 30.0 / 365.0
N_STEPS = 30
N_TRAIN = 800_000     # bumped from 600k; 5-Heston memory-bound near here
N_TEST = 150_000
EPOCHS = 50
BATCH = 1024
LR = 5e-3
SEEDS = [1, 7, 42, 101, 2026, 11, 23, 89, 313, 6004]   # 10 seeds for stable ratio


def simulate_multi_heston(n_models: int, n_paths: int, seed: int) -> dict:
    S1 = np.zeros((n_paths, N_STEPS + 1, n_models), dtype=np.float32)
    V = np.zeros((n_paths, N_STEPS + 1, n_models), dtype=np.float32)
    S2 = np.zeros((n_paths, N_STEPS + 1, n_models), dtype=np.float32)
    sim = HestonSimulator(HESTON)
    for h in range(n_models):
        out = sim.simulate(n_paths, N_STEPS, T, seed=seed + 100 * h)
        S1[..., h] = out["S"]
        V[..., h] = out["V"]
        S2[..., h] = variance_swap_price(out["t"], out["V"], out["IV"], T, HESTON.alpha, HESTON.b)
    return {"S1": S1, "V": V, "S2": S2}


def build_tensors(sim: dict, n_models: int):
    S1 = sim["S1"]; V = sim["V"]; S2 = sim["S2"]
    feats = np.concatenate([np.log(S1[:, :-1, :]), V[:, :-1, :]], axis=-1)
    prices = np.concatenate([S1, S2], axis=-1)
    payoff = np.maximum(S1[:, -1, :] - K, 0.0).sum(axis=-1)
    return feats, prices, payoff


def train_one(feat_t, price_t, payoff_t, p0_q, feature_dim, d, hidden, seed):
    torch.manual_seed(seed)
    strategy = HedgingStrategy(
        n_steps=feat_t.shape[1], feature_dim=feature_dim, d=d,
        hidden_dims=(hidden, hidden), variant="semi_recurrent", normalisation="batch",
    )
    cfg = TrainConfig(
        n_epochs=EPOCHS, batch_size=BATCH, lr=LR, device="cpu",
        seed=seed, p0=p0_q, progress=False, log_every=0,
    )
    Trainer(strategy, MeanVariance(), NoCost(), cfg).fit(feat_t, price_t, payoff_t)
    return strategy


def run() -> dict:
    ensure_dirs()
    print(f"5.4 multi-seed (single + 5-Heston, MSE): {len(SEEDS)} seeds")

    sim1_test = simulate_multi_heston(1, N_TEST, seed=102)
    f1_te, p1_te, z1_te = build_tensors(sim1_test, 1)
    f1_te_t, p1_te_t, z1_te_t = to_tensor(f1_te), to_tensor(p1_te), to_tensor(z1_te)
    q1 = float(z1_te.mean())

    sim5_test = simulate_multi_heston(5, N_TEST, seed=202)
    f5_te, p5_te, z5_te = build_tensors(sim5_test, 5)
    f5_te_t, p5_te_t, z5_te_t = to_tensor(f5_te), to_tensor(p5_te), to_tensor(z5_te)
    q5 = float(z5_te.mean())
    print(f"  q (single)  = {q1:.4f}, q (5-sum) = {q5:.4f}")

    evaluator = Evaluator(device="cpu")
    runs = []

    for s in SEEDS:
        sim1_tr = simulate_multi_heston(1, N_TRAIN, seed=101 + 17 * s)
        f1_tr, p1_tr, z1_tr = build_tensors(sim1_tr, 1)
        f1, p1, z1 = to_tensor(f1_tr), to_tensor(p1_tr), to_tensor(z1_tr)
        t0 = time.time()
        strat1 = train_one(f1, p1, z1, q1, feature_dim=2, d=2, hidden=2 + 15, seed=s)
        dt1 = time.time() - t0
        rep1 = evaluator.evaluate(strat1, f1_te_t, p1_te_t, z1_te_t, NoCost(),
                                  risk_measure=MeanVariance(), p0=q1)
        mse_single = rep1.summary["mse"]

        sim5_tr = simulate_multi_heston(5, N_TRAIN, seed=201 + 19 * s)
        f5_tr, p5_tr, z5_tr = build_tensors(sim5_tr, 5)
        f5, p5, z5 = to_tensor(f5_tr), to_tensor(p5_tr), to_tensor(z5_tr)
        t0 = time.time()
        strat5 = train_one(f5, p5, z5, q5, feature_dim=10, d=10, hidden=12 * 5, seed=s + 1000)
        dt5 = time.time() - t0
        rep5 = evaluator.evaluate(strat5, f5_te_t, p5_te_t, z5_te_t, NoCost(),
                                  risk_measure=MeanVariance(), p0=q5)
        mse_multi = rep5.summary["mse"]

        ratio = mse_multi / (5.0 * mse_single)
        runs.append({
            "seed": s,
            "mse_single": mse_single,
            "mse_multi": mse_multi,
            "ratio_5x": ratio,
            "wallclock_single_s": dt1,
            "wallclock_multi_s": dt5,
        })
        print(f"  seed={s}: mse_1={mse_single:.4f}, mse_5={mse_multi:.4f}, ratio={ratio:.4f}")

    arr = lambda key: np.array([r[key] for r in runs])
    summary = {
        "section": "5.4 multi-seed",
        "seeds": SEEDS,
        "runs": runs,
        "mse_single_mean": float(arr("mse_single").mean()),
        "mse_single_std": float(arr("mse_single").std(ddof=1)),
        "mse_multi_mean": float(arr("mse_multi").mean()),
        "mse_multi_std": float(arr("mse_multi").std(ddof=1)),
        "ratio_5x_mean": float(arr("ratio_5x").mean()),
        "ratio_5x_std": float(arr("ratio_5x").std(ddof=1)),
    }
    (TABLES / "exp_5_4_multiseed.json").write_text(json.dumps(summary, indent=2))
    print(f"\nMSE_1 = {summary['mse_single_mean']:.4f} ± {summary['mse_single_std']:.4f}")
    print(f"MSE_5 = {summary['mse_multi_mean']:.4f} ± {summary['mse_multi_std']:.4f}")
    print(f"Ratio = {summary['ratio_5x_mean']:.4f} ± {summary['ratio_5x_std']:.4f}")
    return summary


if __name__ == "__main__":
    run()
