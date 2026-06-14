"""Benchmark optimized streaming on the N=2M cache, 2 epochs."""
from __future__ import annotations

import sys, time
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_ROOT))

import numpy as np
import torch
from deep_hedging.costs import NoCost
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import MeanVariance

from streaming import train_streaming

CACHE = "results/paths/sp500_T30_N2000000_seed900_train.h5"
KEEP_IDX = np.arange(0, 31, 5, dtype=np.int64)
P0 = 0.012
K = 1.0

torch.manual_seed(0)
strat = HedgingStrategy(n_steps=6, feature_dim=1, d=1, hidden_dims=(20,20),
                       variant="semi_recurrent", normalisation="batch")
print("Starting optimised 2-epoch benchmark on N=2M cache, batch=1024...")
t0 = time.time()
hist = train_streaming(
    strategy=strat, risk_measure=MeanVariance(), cost_fn=NoCost(),
    h5_path=CACHE, keep_idx=KEEP_IDX, K=K, p0=P0,
    n_epochs=2, batch_size=1024, lr=1e-4, device="cpu",
    seed=0, log_every=1,
)
wall = time.time() - t0
print(f"\nTotal wall = {wall:.1f}s for 2 epochs at N=2M → {wall/2:.1f}s/epoch")
print(f"Extrapolation to N=20M, 30 epochs: ~{wall/2 * 10 * 30 / 60:.0f} min per window")
