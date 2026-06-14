"""Test 3 architectures × T=240 + sigma feature to find best for §5.5."""
from __future__ import annotations
import sys, time
from pathlib import Path
EXP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_ROOT))

import numpy as np, pandas as pd, torch
from deep_hedging.benchmarks import practitioner_bs_hedge, realized_vol_filter
from deep_hedging.costs import NoCost
from deep_hedging.markets import bs_call_price, fit_gjr_garch, simulate_gjr_garch, simulate_gjr_garch_chunked
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import MeanVariance
from deep_hedging.training import Evaluator
from _common import PATHS, to_tensor
from streaming import train_streaming

T_days, rebal, seed = 240, 10, 910
n_rebal = T_days // rebal
N_TRAIN, N_TEST, EPOCHS, BATCH, LR = 200_000, 50_000, 30, 2048, 1e-4

closes = pd.read_parquet("data/sp500/GSPC_close.parquet")["close"]
log_returns = np.log(closes / closes.shift(1)).dropna().values
train_returns = log_returns[:-T_days]
fit = fit_gjr_garch(train_returns)
sigma_bs = float(train_returns.std() * np.sqrt(252.0))
times = np.linspace(0.0, T_days/252.0, n_rebal+1)
T = float(times[-1])
K = 1.0
q_bs = float(bs_call_price(1.0, K, T, sigma_bs))
keep_idx = np.arange(0, T_days+1, rebal, dtype=np.int64)
garch_params = dict(omega=fit.omega, alpha=fit.alpha, beta=fit.beta, gamma=fit.gamma,
                    mu=fit.mu, sigma2_0=fit.last_sigma2)

train_h5 = PATHS / f"sp500_T{T_days}_N{N_TRAIN}_seed{seed}_smoke.h5"
# already simulated

test_sim = simulate_gjr_garch(fit, s0=1.0, n_paths=N_TEST, n_steps=T_days, seed=seed+11)
test_S_full = test_sim["S"]
test_S = test_S_full[:, keep_idx]
payoff_te = np.maximum(test_S[:, -1] - K, 0.0)
test_lr = np.diff(np.log(test_S_full), axis=1)
test_sigma2 = realized_vol_filter(test_lr, **{k:v for k,v in garch_params.items()})
test_sigma_ann = np.sqrt(test_sigma2 * 252.0)[:, keep_idx]
feat_te = np.stack([np.log(test_S[:, :-1]), np.log(test_sigma_ann[:, :-1])], axis=-1)
price_te = test_S[..., None]

bs_holdings = practitioner_bs_hedge(S=test_S, sigma=test_sigma_ann, K=K, times_in_years=times, T=T)
diffs = test_S[:, 1:] - test_S[:, :-1]
bs_pnl = -payoff_te + q_bs + (bs_holdings * diffs).sum(axis=-1)
bs_mse = float((bs_pnl**2).mean())
print(f"BS reference MSE = {bs_mse:.6f}")

configs = [
    ("simpler    hidden=(20,20)", "simpler",       (20,20)),
    ("semi-rec  hidden=(20,20)", "semi_recurrent",(20,20)),
    ("simpler    hidden=(40,40)", "simpler",       (40,40)),
    ("simpler    hidden=(32,32,32)", "simpler",    (32,32,32)),
]
for label, variant, hidden in configs:
    torch.manual_seed(seed)
    strat = HedgingStrategy(n_steps=n_rebal, feature_dim=2, d=1, hidden_dims=hidden,
                           variant=variant, normalisation="batch")
    t0 = time.time()
    train_streaming(strategy=strat, risk_measure=MeanVariance(), cost_fn=NoCost(),
                    h5_path=train_h5, keep_idx=keep_idx, K=K, p0=q_bs,
                    n_epochs=EPOCHS, batch_size=BATCH, lr=LR, device="cpu",
                    seed=seed, log_every=0, garch_params=garch_params)
    evaluator = Evaluator(device="cpu")
    rep = evaluator.evaluate(strat, to_tensor(feat_te), to_tensor(price_te), to_tensor(payoff_te),
                              NoCost(), risk_measure=MeanVariance(), p0=q_bs)
    deep_mse = rep.summary["mse"]
    print(f"  {label:30s}: deep_mse={deep_mse:.6f}  ratio={deep_mse/bs_mse:.2f}  ({time.time()-t0:.0f}s)")
