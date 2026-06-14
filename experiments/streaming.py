"""HDF5-backed streaming training for memory-tight deep-hedge runs.

The Apple-Silicon laptop on which the publication numbers are produced has
16 GB of RAM.  At the article's $N = 2 \cdot 10^7$ training paths and
$T_{\mathrm{days}} = 240$, the path tensor alone is $\sim 19$ GB, well
beyond the available headroom.

This module decouples *path simulation* from *training* via an HDF5
cache: paths are written once with ``simulate_gjr_garch_chunked``, then
read back in mini-batches during training.  A custom training loop
replicates the relevant bits of ``deep_hedging.training.Trainer.fit`` so
the rest of the deep-hedging pipeline is untouched.
"""
from __future__ import annotations

import time
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn


def _garch_sigma2_path(log_returns: np.ndarray, omega: float, alpha: float,
                       beta: float, gamma: float, mu: float,
                       sigma2_0: float) -> np.ndarray:
    """Vectorised GJR-GARCH(1,1) conditional-variance recursion.

    log_returns: (B, T) array of one-step log returns.
    Returns (B, T+1) array of sigma^2_k (annualisation factor not applied here).
    """
    B, T = log_returns.shape
    eps = log_returns - mu
    sigma2 = np.empty((B, T + 1), dtype=np.float64)
    sigma2[:, 0] = sigma2_0
    eps2 = eps * eps
    neg = (eps < 0.0).astype(np.float64)
    for k in range(T):
        sigma2[:, k + 1] = (
            omega + alpha * eps2[:, k] + beta * sigma2[:, k]
            + gamma * eps2[:, k] * neg[:, k]
        )
    return np.clip(sigma2, a_min=1e-16, a_max=None)


def train_streaming(
    *,
    strategy: nn.Module,
    risk_measure: nn.Module,
    cost_fn: nn.Module,
    h5_path: str | Path,
    keep_idx: np.ndarray,
    K: float,
    p0: float,
    n_epochs: int,
    batch_size: int,
    lr: float,
    device: str = "cpu",
    seed: int | None = None,
    grad_clip: float | None = None,
    log_every: int = 10,
    save_every: int = 0,
    checkpoint_dir: str | Path | None = None,
    garch_params: dict | None = None,
) -> dict:
    """Mini-batch SGD training that reads paths from an HDF5 file on demand.

    Parameters
    ----------
    strategy, risk_measure, cost_fn : nn.Module
        Same interface as :class:`deep_hedging.training.Trainer`.
    h5_path : path
        HDF5 file produced by ``simulate_gjr_garch_chunked``.  Must contain
        a dataset ``"S"`` of shape ``(n_paths, n_steps + 1)``.
    keep_idx : 1d int array
        Indices into the time axis of the path that are kept as
        rebalancing dates (e.g. weekly: every 5; bi-weekly: every 10).
    K : float
        Strike of the European call ``Z = (S_T - K)^+``.
    p0 : float
        Initial cash injection (eq.~(1)).
    """
    dev = torch.device(device)
    strategy = strategy.to(dev).train()
    risk_measure = risk_measure.to(dev)
    cost_fn = cost_fn.to(dev)

    params = (
        list(strategy.parameters())
        + [p for p in risk_measure.parameters() if p.requires_grad]
    )
    optimizer = torch.optim.Adam(params, lr=lr)

    if seed is not None:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
    else:
        rng = np.random.default_rng()

    history: dict[str, list] = {"epoch": [], "loss": [], "w": []}

    # Resume from latest checkpoint if present
    start_epoch = 0
    if checkpoint_dir is not None:
        ckpt_dir = Path(checkpoint_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpts = sorted(ckpt_dir.glob("strategy_epoch_*.pt"))
        if ckpts:
            latest = ckpts[-1]
            try:
                state = torch.load(latest, map_location=dev, weights_only=False)
                strategy.load_state_dict(state["strategy"])
                risk_measure.load_state_dict(state["risk_measure"])
                optimizer.load_state_dict(state["optimizer"])
                start_epoch = int(state["epoch"]) + 1
                if "history" in state:
                    history = state["history"]
                print(f"  RESUMED from {latest.name} at epoch {start_epoch}", flush=True)
            except Exception as e:
                print(f"  WARN: failed to resume from {latest}: {e}; starting from epoch 0", flush=True)
                start_epoch = 0

    # Chunked-preload streaming: read CHUNK paths into RAM, minibatch in
    # memory, then advance. Eliminates the 98%-I/O bottleneck of per-batch
    # h5py fancy indexing (~50x speedup confirmed via profile).
    CHUNK = 500_000

    with h5py.File(h5_path, "r") as f:
        S_ds = f["S"]
        n_paths = S_ds.shape[0]
        n_batches = max(1, n_paths // batch_size)
        # Annualisation factor (252 trading days) for vol features
        ANN = 252.0
        for epoch in range(start_epoch, n_epochs):
            t0 = time.time()
            chunk_starts = list(range(0, n_paths, CHUNK))
            rng.shuffle(chunk_starts)
            running = 0.0
            batches_done = 0
            for c_start in chunk_starts:
                c_end = min(n_paths, c_start + CHUNK)
                # Read FULL chunk (all timesteps) when GARCH features required
                # so we can run the conditional-variance filter; else only the
                # keep_idx columns to minimise I/O.
                if garch_params is not None:
                    S_chunk_full = S_ds[c_start:c_end][:, :]
                    log_S_full = np.log(S_chunk_full)
                    log_rets = log_S_full[:, 1:] - log_S_full[:, :-1]
                    sigma2_full = _garch_sigma2_path(
                        log_rets,
                        omega=garch_params["omega"],
                        alpha=garch_params["alpha"],
                        beta=garch_params["beta"],
                        gamma=garch_params["gamma"],
                        mu=garch_params["mu"],
                        sigma2_0=garch_params["sigma2_0"],
                    )
                    sigma_chunk = np.sqrt(sigma2_full * ANN).astype(np.float32)
                    S_chunk = S_chunk_full[:, keep_idx]
                    sigma_chunk_keep = sigma_chunk[:, keep_idx]
                else:
                    S_chunk = S_ds[c_start:c_end][:, keep_idx]
                    sigma_chunk_keep = None
                perm = rng.permutation(c_end - c_start)
                n_in_chunk = max(1, (c_end - c_start) // batch_size)
                for b in range(n_in_chunk):
                    idx = perm[b * batch_size: (b + 1) * batch_size]
                    S_batch = S_chunk[idx]

                    S_t = torch.from_numpy(np.ascontiguousarray(S_batch)).to(dev, dtype=torch.float32)
                    if sigma_chunk_keep is not None:
                        sigma_batch = sigma_chunk_keep[idx]
                        sigma_t = torch.from_numpy(np.ascontiguousarray(sigma_batch)).to(dev, dtype=torch.float32)
                        feat = torch.stack(
                            [torch.log(S_t[:, :-1]), torch.log(sigma_t[:, :-1])],
                            dim=-1,
                        )
                    else:
                        feat = torch.log(S_t[:, :-1]).unsqueeze(-1)
                    price = S_t.unsqueeze(-1)
                    payoff = torch.clamp(S_t[:, -1] - K, min=0.0)

                    optimizer.zero_grad()
                    holdings = strategy(feat)
                    s_diff = price[:, 1:, :] - price[:, :-1, :]
                    gains = (holdings * s_diff).sum(dim=(1, 2))
                    cost = cost_fn.total_cost(holdings, price)
                    pnl = -payoff + p0 + gains - cost
                    loss = risk_measure(pnl)
                    loss.backward()
                    if grad_clip is not None:
                        torch.nn.utils.clip_grad_norm_(params, grad_clip)
                    optimizer.step()
                    running += loss.item()
                    batches_done += 1

            mean_loss = running / max(1, batches_done)
            history["epoch"].append(epoch)
            history["loss"].append(mean_loss)
            w_param = getattr(risk_measure, "w", None)
            history["w"].append(float(w_param.detach().cpu())
                                if isinstance(w_param, nn.Parameter)
                                else float("nan"))

            if log_every and (epoch % log_every == 0 or epoch + 1 == n_epochs):
                dt = time.time() - t0
                w_val = history["w"][-1]
                print(
                    f"  epoch {epoch+1:3d}/{n_epochs}  loss={mean_loss:.6f}  "
                    f"w={w_val:.4f}  ({dt:.1f}s)",
                    flush=True,
                )

            if save_every and checkpoint_dir is not None and (epoch + 1) % save_every == 0:
                ckpt_path = Path(checkpoint_dir) / f"strategy_epoch_{epoch:05d}.pt"
                try:
                    torch.save(
                        {
                            "strategy": strategy.state_dict(),
                            "risk_measure": risk_measure.state_dict(),
                            "optimizer": optimizer.state_dict(),
                            "epoch": epoch,
                            "history": history,
                        },
                        ckpt_path,
                    )
                except Exception as e:
                    print(f"  WARN: checkpoint save failed at epoch {epoch}: {e}", flush=True)

    return history


@torch.no_grad()
def eval_streaming(
    *,
    strategy: nn.Module,
    cost_fn: nn.Module,
    h5_path: str | Path,
    keep_idx: np.ndarray,
    K: float,
    p0: float,
    batch_size: int = 4096,
    device: str = "cpu",
) -> dict[str, float | np.ndarray]:
    """Evaluate the deep hedge on an HDF5 path-cache, in batches.

    Returns mean/std/MSE/CVaR_99 of the realised P&L and the full P&L array.
    """
    dev = torch.device(device)
    strategy = strategy.to(dev).eval()
    cost_fn = cost_fn.to(dev)

    all_pnl: list[np.ndarray] = []
    with h5py.File(h5_path, "r") as f:
        S_ds = f["S"]
        n_paths = S_ds.shape[0]
        for start in range(0, n_paths, batch_size):
            end = min(n_paths, start + batch_size)
            S_full = S_ds[start:end]
            S_batch = S_full[:, keep_idx]
            S_t = torch.from_numpy(np.ascontiguousarray(S_batch)).to(dev, dtype=torch.float32)
            feat = torch.log(S_t[:, :-1]).unsqueeze(-1)
            price = S_t.unsqueeze(-1)
            payoff = torch.clamp(S_t[:, -1] - K, min=0.0)
            holdings = strategy(feat)
            s_diff = price[:, 1:, :] - price[:, :-1, :]
            gains = (holdings * s_diff).sum(dim=(1, 2))
            cost = cost_fn.total_cost(holdings, price)
            pnl = -payoff + p0 + gains - cost
            all_pnl.append(pnl.detach().cpu().numpy())
    pnl = np.concatenate(all_pnl)
    mse = float((pnl ** 2).mean())
    cvar_99 = float(-np.sort(pnl)[: max(1, int(0.01 * pnl.size))].mean())
    return {
        "pnl": pnl,
        "mean": float(pnl.mean()),
        "std": float(pnl.std()),
        "mse": mse,
        "cvar_0.99": cvar_99,
    }
