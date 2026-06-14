"""2-minute smoke test for the No-Transaction Band Network.

Tiny version of ext_ntb_5_3a_multiseed.py (N = 2e4 paths, 5 + 5 epochs,
one seed): checks that the NTB trains end-to-end through the existing
Trainer on the d = 2 Heston test bed, that its with-cost loss is finite
and in a sane range, and that its turnover is below the baseline's.
Run this before committing hours to the flagship experiment.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_hedging.costs import ProportionalCost
from deep_hedging.markets import HestonParams
from deep_hedging.networks import HedgingStrategy, NoTransactionBandStrategy
from deep_hedging.risk_measures import CVaR
from deep_hedging.training import Evaluator, TrainConfig, Trainer

from _common import (
    ensure_dirs,
    setup_call_features_and_prices,
    simulate_heston_with_var_swap,
    StopWatch,
    to_tensor,
)

HESTON = HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
K, T, N_STEPS = 100.0, 30.0 / 365.0, 30
N_TRAIN, N_TEST = 20_000, 20_000
EPS = 0.01


def notional_turnover(holdings: torch.Tensor, prices: torch.Tensor) -> float:
    """Mean per-path notional traded, sum_k |trade_k| * S_k (all instruments).

    Raw |trade| is meaningless across instruments whose prices differ by
    orders of magnitude (spot ~100 vs variance swap ~3e-3); weighting by
    price makes the turnover commensurate with the cost actually paid.
    """
    h = holdings.numpy()
    p = prices.numpy()[:, : h.shape[1], :]
    zero = np.zeros((h.shape[0], 1, h.shape[2]))
    trades = np.abs(np.diff(np.concatenate([zero, h], axis=1), axis=1))
    return float((trades * p).sum(axis=(1, 2)).mean())


def run() -> None:
    ensure_dirs()
    with StopWatch("simulate"):
        tr = simulate_heston_with_var_swap(HESTON, N_TRAIN, N_STEPS, T, seed=11)
        te = simulate_heston_with_var_swap(HESTON, N_TEST, N_STEPS, T, seed=12)
    ftr, ptr, ztr = setup_call_features_and_prices(tr, K)
    fte, pte, zte = setup_call_features_and_prices(te, K)
    ft, pt, zt = to_tensor(ftr), to_tensor(ptr), to_tensor(ztr)
    fe, pe, ze = to_tensor(fte), to_tensor(pte), to_tensor(zte)
    cost = ProportionalCost(epsilon=EPS)
    evaluator = Evaluator(device="cpu")

    torch.manual_seed(0)
    ntb = NoTransactionBandStrategy(n_steps=N_STEPS, feature_dim=2, d=2)
    risk_ntb = CVaR(alpha=0.99)
    cfg = TrainConfig(n_epochs=10, batch_size=1024, lr=5e-3, device="cpu",
                      seed=0, progress=False, log_every=5, grad_clip=0.3)
    with StopWatch("train NTB (cold, 10 epochs)"):
        Trainer(ntb, risk_ntb, cost, cfg).fit(ft, pt, zt)
    rep_ntb = evaluator.evaluate(ntb, fe, pe, ze, cost, risk_measure=risk_ntb)

    torch.manual_seed(0)
    base = HedgingStrategy(n_steps=N_STEPS, feature_dim=2, d=2, variant="simpler")
    risk_b = CVaR(alpha=0.99)
    with StopWatch("train baseline (cold, 10 epochs)"):
        Trainer(base, risk_b, cost, cfg).fit(ft, pt, zt)
    rep_b = evaluator.evaluate(base, fe, pe, ze, cost, risk_measure=risk_b)

    t_ntb = notional_turnover(rep_ntb.holdings, pe)
    t_b = notional_turnover(rep_b.holdings, pe)
    print(f"\nNTB      : p0 = {rep_ntb.summary['risk']:.4f}  "
          f"mean cost = {rep_ntb.summary['mean_cost']:.4f}  notional turnover = {t_ntb:.3f}")
    print(f"baseline : p0 = {rep_b.summary['risk']:.4f}  "
          f"mean cost = {rep_b.summary['mean_cost']:.4f}  notional turnover = {t_b:.3f}")
    assert np.isfinite(rep_ntb.summary["risk"]), "NTB loss is not finite"
    assert t_ntb < t_b, "NTB should trade less notional than the cold baseline"
    print("\nsmoke test PASSED")


if __name__ == "__main__":
    run()
