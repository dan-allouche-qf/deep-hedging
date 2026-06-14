"""Smoke test for §5.5 with sigma_path 2nd feature.

Goal: verify the 2-feature deep hedge at small N can at least match (or
beat) BS at T_days=30 in a 5-min smoke test. If deep>BS by <2x, the
feature is helping; if deep<BS, we have the qualitative reproduction.
"""
from __future__ import annotations

import sys, time
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_ROOT))

import exp_5_5_sp500 as M

M.N_TRAIN = 200_000
M.EPOCHS = 10

print("=" * 60)
print("SMOKE: §5.5 with sigma_path feature (T=30 only, N=200k, 10 epochs)")
print("=" * 60)
import numpy as np, pandas as pd, torch
from deep_hedging.benchmarks import practitioner_bs_hedge, realized_vol_filter
from deep_hedging.costs import NoCost
from deep_hedging.markets import bs_call_price, fit_gjr_garch, simulate_gjr_garch, simulate_gjr_garch_chunked
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import CVaR
from deep_hedging.training import Evaluator
from _common import PATHS, to_tensor

DATA = Path("data/sp500/GSPC_close.parquet")
closes = pd.read_parquet(DATA)["close"]
log_returns = np.log(closes / closes.shift(1)).dropna().values
print(f"  {len(log_returns)} log-returns")

T_days = 30
rebal = 5
seed = 900
n_rebal = T_days // rebal

train_returns = log_returns[:-T_days]
fit = fit_gjr_garch(train_returns)
sigma_bs = float(train_returns.std() * np.sqrt(252.0))
times = np.linspace(0.0, T_days/252.0, n_rebal+1)
T = float(times[-1])
K = 1.0
q_bs = float(bs_call_price(1.0, K, T, sigma_bs))
keep_idx = np.arange(0, T_days+1, rebal, dtype=np.int64)

train_h5 = PATHS / f"sp500_T{T_days}_N{M.N_TRAIN}_seed{seed}_smoke.h5"
if not train_h5.exists():
    print(f"  simulating {M.N_TRAIN} paths to {train_h5.name}")
    simulate_gjr_garch_chunked(fit, s0=1.0, n_paths=M.N_TRAIN, n_steps=T_days,
                                cache_path=train_h5, chunk_paths=50_000, seed=seed)

torch.manual_seed(seed)
strat = HedgingStrategy(n_steps=n_rebal, feature_dim=2, d=1, hidden_dims=(20,20),
                       variant="semi_recurrent", normalisation="batch")

garch_params = dict(omega=fit.omega, alpha=fit.alpha, beta=fit.beta, gamma=fit.gamma,
                    mu=fit.mu, sigma2_0=fit.last_sigma2)

from streaming import train_streaming
t0 = time.time()
train_streaming(
    strategy=strat, risk_measure=CVaR(alpha=0.75), cost_fn=NoCost(),
    h5_path=train_h5, keep_idx=keep_idx, K=K, p0=q_bs,
    n_epochs=M.EPOCHS, batch_size=2048, lr=1e-4, device="cpu",
    seed=seed, log_every=1,
    garch_params=garch_params,
)
print(f"  train done in {time.time()-t0:.1f}s")

# Test eval
test_sim = simulate_gjr_garch(fit, s0=1.0, n_paths=100_000, n_steps=T_days, seed=seed+11)
test_S_full = test_sim["S"]
test_S = test_S_full[:, keep_idx]
payoff_te = np.maximum(test_S[:, -1] - K, 0.0)
test_lr = np.diff(np.log(test_S_full), axis=1)
test_sigma2 = realized_vol_filter(test_lr, omega=fit.omega, alpha=fit.alpha,
                                   beta=fit.beta, gamma=fit.gamma, mu=fit.mu,
                                   sigma2_0=fit.last_sigma2)
test_sigma_ann = np.sqrt(test_sigma2 * 252.0)[:, keep_idx]
feat_te = np.stack([np.log(test_S[:, :-1]), np.log(test_sigma_ann[:, :-1])], axis=-1)
price_te = test_S[..., None]

evaluator = Evaluator(device="cpu")
rep = evaluator.evaluate(strat, to_tensor(feat_te), to_tensor(price_te), to_tensor(payoff_te),
                          NoCost(), risk_measure=CVaR(alpha=0.75), p0=q_bs)
deep_mse = rep.summary["mse"]

bs_holdings = practitioner_bs_hedge(S=test_S, sigma=test_sigma_ann, K=K,
                                      times_in_years=times, T=T)
diffs = test_S[:, 1:] - test_S[:, :-1]
bs_gains = (bs_holdings * diffs).sum(axis=-1)
bs_pnl = -payoff_te + q_bs + bs_gains
bs_mse = float((bs_pnl**2).mean())

print()
print(f"=== SMOKE RESULT (T=30, N=200k, 10 epochs) ===")
print(f"  deep MSE = {deep_mse:.6f}")
print(f"  bs   MSE = {bs_mse:.6f}")
print(f"  ratio   = {deep_mse/bs_mse:.2f}  (target < 1)")
