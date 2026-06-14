"""Test §5.3a with wider networks. Current best is p0=4.83 at hidden=(d+15,d+15)=(17,17).
Try wider to see if local optimum can be escaped."""
from __future__ import annotations
import sys, time, copy
from pathlib import Path
EXP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_ROOT))

import numpy as np, torch
from deep_hedging.costs import NoCost, ProportionalCost
from deep_hedging.markets import HestonParams
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import CVaR
from deep_hedging.training import Evaluator, TrainConfig, Trainer
from _common import PATHS, setup_call_features_and_prices, simulate_heston_with_var_swap, to_tensor

HESTON = HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
K, T, N_STEPS = 100.0, 30.0/365.0, 30
N_TRAIN, N_TEST = 500_000, 100_000
EPS, BATCH = 0.01, 1024
PRETRAIN, FINETUNE = 60, 100
LR_PRE, LR_FT = 5e-3, 5e-4

train_sim = simulate_heston_with_var_swap(HESTON, N_TRAIN, N_STEPS, T, seed=11, cache_dir=PATHS)
test_sim  = simulate_heston_with_var_swap(HESTON, N_TEST,  N_STEPS, T, seed=12, cache_dir=PATHS)
feat_tr,price_tr,payoff_tr = setup_call_features_and_prices(train_sim, K)
feat_te,price_te,payoff_te = setup_call_features_and_prices(test_sim, K)
ft,pt,zt = to_tensor(feat_tr), to_tensor(price_tr), to_tensor(payoff_tr)
fe,pe,ze = to_tensor(feat_te), to_tensor(price_te), to_tensor(payoff_te)

evaluator = Evaluator(device="cpu")
cost_eps = ProportionalCost(epsilon=EPS)
print(f"q (MC) = {float(payoff_te.mean()):.4f}, paper p0=3.49 @ alpha=0.99 with cost")
print()

configs = [
    ("simpler hidden=(17,17) [baseline]", "simpler", (17,17)),
    ("simpler hidden=(32,32)", "simpler", (32,32)),
    ("simpler hidden=(64,64)", "simpler", (64,64)),
    ("simpler hidden=(32,32,32)", "simpler", (32,32,32)),
]
for label, variant, hidden in configs:
    seed = 11
    torch.manual_seed(seed)
    strat = HedgingStrategy(n_steps=N_STEPS, feature_dim=2, d=2, variant=variant,
                            hidden_dims=hidden, normalisation="batch")
    # Warm-start at alpha=0.5 no-cost
    risk_warm = CVaR(alpha=0.5)
    cfg = TrainConfig(n_epochs=PRETRAIN, batch_size=BATCH, lr=LR_PRE, device="cpu",
                      seed=seed, progress=False, log_every=0, grad_clip=0.3)
    t0 = time.time()
    Trainer(strat, risk_warm, NoCost(), cfg).fit(ft, pt, zt)
    # Fine-tune at alpha=0.99 with cost
    risk_ft = CVaR(alpha=0.99)
    cfg2 = TrainConfig(n_epochs=FINETUNE, batch_size=BATCH, lr=LR_FT, device="cpu",
                       seed=seed+1000, progress=False, log_every=0, grad_clip=0.3)
    Trainer(strat, risk_ft, cost_eps, cfg2).fit(ft, pt, zt)
    rep = evaluator.evaluate(strat, fe, pe, ze, cost_eps, risk_measure=risk_ft)
    p0 = rep.summary["risk"]
    print(f"  {label:40s}: p0={p0:.4f}  ({time.time()-t0:.0f}s)")
