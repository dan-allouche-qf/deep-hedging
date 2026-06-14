"""Profile §5.5 streaming bottleneck.

Compares (a) current per-batch random h5py fancy indexing,
         (b) chunk-preload-then-minibatch in RAM,
         (c) same but on MPS device,
         (d) same with batch=4096.
Each variant runs a fixed budget (50 batches of 1024) over the same HDF5
cache; we report wall-clock and a per-batch breakdown of io / fwd / bwd.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn

EXP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_ROOT))

# Use deep_hedging components for realistic forward/backward
sys.path.insert(0, str(EXP_ROOT.parent / "src"))
from deep_hedging.costs import NoCost
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import MeanVariance


CACHE_2M = Path("results/paths/sp500_T30_N2000000_seed900_train.h5")
T_DAYS = 30
REBAL = 5
N_REBAL = T_DAYS // REBAL  # 6
KEEP_IDX = np.arange(0, T_DAYS + 1, REBAL, dtype=np.int64)  # 7 points
K = 1.0
P0 = 0.012


def build_strategy(device):
    torch.manual_seed(0)
    s = HedgingStrategy(
        n_steps=N_REBAL, feature_dim=1, d=1,
        hidden_dims=(20, 20), variant="semi_recurrent",
        normalisation="batch",
    ).to(device).train()
    return s


def run_minibatch(strat, S_batch, dev, risk, cost, opt):
    """One full mini-batch: forward + backward + step. Returns (fwd_s, bwd_s)."""
    t0 = time.perf_counter()
    S_t = torch.from_numpy(np.ascontiguousarray(S_batch)).to(dev, dtype=torch.float32)
    feat = torch.log(S_t[:, :-1]).unsqueeze(-1)
    price = S_t.unsqueeze(-1)
    payoff = torch.clamp(S_t[:, -1] - K, min=0.0)
    opt.zero_grad()
    holdings = strat(feat)
    s_diff = price[:, 1:, :] - price[:, :-1, :]
    gains = (holdings * s_diff).sum(dim=(1, 2))
    cost_v = cost.total_cost(holdings, price)
    pnl = -payoff + P0 + gains - cost_v
    loss = risk(pnl)
    t1 = time.perf_counter()
    loss.backward()
    opt.step()
    if dev.type == "mps":
        torch.mps.synchronize()
    t2 = time.perf_counter()
    return t1 - t0, t2 - t1


def variant_a_current(n_batches, batch_size, device):
    """Current implementation: per-batch random fancy indexing."""
    dev = torch.device(device)
    strat = build_strategy(dev)
    risk = MeanVariance().to(dev)
    cost = NoCost()
    opt = torch.optim.Adam(strat.parameters(), lr=1e-4)
    rng = np.random.default_rng(0)

    with h5py.File(CACHE_2M, "r") as f:
        S_ds = f["S"]
        n_paths = S_ds.shape[0]
        perm = rng.permutation(n_paths)

        io_total = 0.0
        fwd_total = 0.0
        bwd_total = 0.0
        t_start = time.perf_counter()
        for b in range(n_batches):
            t0 = time.perf_counter()
            idx_unsorted = perm[b * batch_size: (b + 1) * batch_size]
            idx = np.sort(idx_unsorted)
            S_full = S_ds[idx]
            S_batch = S_full[:, KEEP_IDX]
            t1 = time.perf_counter()
            io_total += t1 - t0

            fwd_s, bwd_s = run_minibatch(strat, S_batch, dev, risk, cost, opt)
            fwd_total += fwd_s
            bwd_total += bwd_s
        wall = time.perf_counter() - t_start

    return wall, io_total, fwd_total, bwd_total


def variant_b_chunked(n_batches, batch_size, device, chunk_size=500_000):
    """Preload a chunk of `chunk_size` paths into RAM, then minibatch."""
    dev = torch.device(device)
    strat = build_strategy(dev)
    risk = MeanVariance().to(dev)
    cost = NoCost()
    opt = torch.optim.Adam(strat.parameters(), lr=1e-4)
    rng = np.random.default_rng(0)

    with h5py.File(CACHE_2M, "r") as f:
        S_ds = f["S"]
        n_paths = S_ds.shape[0]

        io_total = 0.0
        fwd_total = 0.0
        bwd_total = 0.0

        t_start = time.perf_counter()
        # Preload one chunk
        t0 = time.perf_counter()
        chunk_start = 0
        chunk_end = min(chunk_size, n_paths)
        S_chunk = S_ds[chunk_start:chunk_end][:, KEEP_IDX]   # (chunk, 7) in RAM
        io_total += time.perf_counter() - t0

        perm = rng.permutation(chunk_end - chunk_start)
        for b in range(n_batches):
            t0 = time.perf_counter()
            idx_in_chunk = perm[b * batch_size: (b + 1) * batch_size]
            S_batch = S_chunk[idx_in_chunk]
            t1 = time.perf_counter()
            io_total += t1 - t0

            fwd_s, bwd_s = run_minibatch(strat, S_batch, dev, risk, cost, opt)
            fwd_total += fwd_s
            bwd_total += bwd_s
        wall = time.perf_counter() - t_start

    return wall, io_total, fwd_total, bwd_total


def main():
    N_BATCHES = 50
    BATCH_DEFAULT = 1024
    BATCH_BIG = 4096
    CHUNK = 500_000

    print(f"=== Profile §5.5 streaming bottleneck ===")
    print(f"Cache: {CACHE_2M}")
    print(f"Bench: {N_BATCHES} batches × batch_size, on T={T_DAYS} d (n_rebal={N_REBAL})")
    print()

    cases = [
        ("A: current  bs=1024  CPU", lambda: variant_a_current(N_BATCHES, BATCH_DEFAULT, "cpu")),
        ("B: chunked  bs=1024  CPU", lambda: variant_b_chunked(N_BATCHES, BATCH_DEFAULT, "cpu", CHUNK)),
        ("B: chunked  bs=4096  CPU", lambda: variant_b_chunked(N_BATCHES, BATCH_BIG, "cpu", CHUNK)),
        ("B: chunked  bs=1024  MPS", lambda: variant_b_chunked(N_BATCHES, BATCH_DEFAULT, "mps", CHUNK)),
        ("B: chunked  bs=4096  MPS", lambda: variant_b_chunked(N_BATCHES, BATCH_BIG, "mps", CHUNK)),
    ]

    print(f"{'case':<32} {'wall_s':>8} {'io_s':>8} {'fwd_s':>8} {'bwd_s':>8} {'paths/s':>10}")
    print("-" * 86)
    for label, fn in cases:
        wall, io, fwd, bwd = fn()
        bs = BATCH_BIG if "4096" in label else BATCH_DEFAULT
        throughput = N_BATCHES * bs / wall
        print(f"{label:<32} {wall:>8.2f} {io:>8.2f} {fwd:>8.2f} {bwd:>8.2f} {throughput:>10,.0f}")


if __name__ == "__main__":
    main()
