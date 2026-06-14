"""Figures for Extension 4 (NTB flagship): convergence, bands, turnover.

Consumes the artefacts of ext_ntb_5_3a_multiseed.py:
  * results/tables/ext_ntb_5_3a_multiseed.json  (validation trajectories)
  * results/models/ext_ntb_seed{s}_{ntb,baseline}.pt
  * results/tables/pnl/ext_ntb_seed{s}_{ntb,baseline}.npz

Produces:
  * fig_ext_ntb_convergence.png -- out-of-sample validation risk per
    epoch, NTB cold-start vs baseline fine-tune phase (mean ± min/max
    band over seeds);
  * fig_ext_ntb_bands.png -- learned no-trade band at k = 15 vs
    log-moneyness, one panel per instrument (spot, variance swap);
  * fig_ext_ntb_pnl_hist.png -- terminal hedging-error distributions;
  * fig_ext_ntb_turnover.png -- per-step notional traded, both arms.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_hedging.markets import HestonParams
from deep_hedging.networks import HedgingStrategy, NoTransactionBandStrategy

from _common import (
    FIGS,
    MODELS,
    PATHS,
    TABLES,
    ensure_dirs,
    setup_call_features_and_prices,
    simulate_heston_with_var_swap,
    to_tensor,
)

HESTON = HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
K, T, N_STEPS = 100.0, 30.0 / 365.0, 30
JPATH = TABLES / "ext_ntb_5_3a_multiseed.json"


def fig_convergence(state: dict) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for arm, color, label in [
        ("ntb", "tab:purple", "NTB (cold start)"),
        ("baseline", "tab:blue", "baseline (fine-tune phase)"),
    ]:
        trajs = []
        for r in state["runs"][arm]:
            v = r.get("val_loss") or r.get("val_loss_fine")
            if v:
                trajs.append(np.asarray(v))
        if not trajs:
            continue
        L = min(len(t) for t in trajs)
        M = np.stack([t[:L] for t in trajs])
        x = np.arange(1, L + 1)
        ax.plot(x, M.mean(axis=0), color=color, label=label)
        ax.fill_between(x, M.min(axis=0), M.max(axis=0), color=color, alpha=0.2)
    base = state.get("baseline_p0_mean")
    if base:
        ax.axhline(base, color="tab:blue", ls=":", lw=1,
                   label=f"baseline final ({base:.2f})")
    ax.set_xlabel("epoch")
    ax.set_ylabel(r"validation $0.99$-CVaR objective")
    ax.set_yscale("log")
    ax.set_title("Extension 4 — training trajectories under transaction costs")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ext_ntb_convergence.png", dpi=150)
    plt.close(fig)


def fig_bands(seed: int = 1, k: int = 15) -> None:
    path = MODELS / f"ext_ntb_seed{seed}_ntb.pt"
    if not path.exists():
        print(f"skip bands figure ({path.name} missing)")
        return
    ntb = NoTransactionBandStrategy(n_steps=N_STEPS, feature_dim=2, d=2,
                                    band_center="free", normalisation="batch")
    ntb.load_state_dict(torch.load(path, map_location="cpu",
                                   weights_only=False)["strategy"])
    ntb.train()  # batch-stats BN, as in evaluation

    # grid of states at step k: log-spot x sqrt(variance) around the mode
    s_grid = np.linspace(90.0, 110.0, 201)
    v_fixed = 0.04
    feats = np.zeros((len(s_grid), N_STEPS, 2), dtype=np.float64)
    feats[:, :, 0] = np.log(s_grid)[:, None]
    feats[:, :, 1] = v_fixed
    with torch.no_grad():
        b_l, b_u = ntb.bands(to_tensor(feats))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    names = ["spot $S^1$", "variance swap $S^2$"]
    for i, ax in enumerate(axes):
        ax.fill_between(s_grid, b_l[:, k, i].numpy(), b_u[:, k, i].numpy(),
                        alpha=0.35, color="tab:purple", label="no-trade band")
        ax.plot(s_grid, 0.5 * (b_l[:, k, i] + b_u[:, k, i]).numpy(),
                color="tab:purple", lw=1, label="band centre")
        ax.set_xlabel("spot $S$")
        ax.set_ylabel(rf"holding $\delta^{{({i + 1})}}$")
        ax.set_title(f"{names[i]}, $k = {k}$, $V = {v_fixed}$")
        ax.grid(alpha=0.3)
        ax.legend()
    fig.suptitle("Extension 4 — learned no-trade bands (d = 2 Heston)")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ext_ntb_bands.png", dpi=150)
    plt.close(fig)


def fig_pnl_hist() -> None:
    pnls = {}
    for arm, label in [("ntb", "NTB"), ("baseline", "baseline")]:
        f = TABLES / "pnl" / f"ext_ntb_seed1_{arm}.npz"
        if f.exists():
            pnls[label] = np.load(f)["pnl"]
    if not pnls:
        print("skip pnl histogram (no npz)")
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for label, x in pnls.items():
        ax.hist(x, bins=80, alpha=0.55, label=label, density=True)
    ax.set_xlabel("terminal hedging error")
    ax.set_ylabel("density")
    ax.set_title(r"Extension 4 — hedging error, $\epsilon = 1\%$, $0.99$-CVaR (seed 1)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ext_ntb_pnl_hist.png", dpi=150)
    plt.close(fig)


def fig_turnover(seed: int = 1) -> None:
    """Per-step notional traded for both arms on a common test sample."""
    n_test = 50_000
    test_sim = simulate_heston_with_var_swap(HESTON, n_test, N_STEPS, T,
                                             seed=12, cache_dir=PATHS)
    feat, price, _ = setup_call_features_and_prices(test_sim, K)
    fe, pe = to_tensor(feat), to_tensor(price)

    fig, ax = plt.subplots(figsize=(7, 4))
    for arm, color in [("ntb", "tab:purple"), ("baseline", "tab:blue")]:
        path = MODELS / f"ext_ntb_seed{seed}_{arm}.pt"
        if not path.exists():
            continue
        if arm == "ntb":
            strat = NoTransactionBandStrategy(n_steps=N_STEPS, feature_dim=2,
                                              d=2, band_center="free",
                                              normalisation="batch")
        else:
            strat = HedgingStrategy(n_steps=N_STEPS, feature_dim=2, d=2,
                                    variant="simpler", normalisation="batch")
        strat.load_state_dict(torch.load(path, map_location="cpu",
                                         weights_only=False)["strategy"])
        strat.train()
        with torch.no_grad():
            h = strat(fe).numpy()
        p = pe.numpy()[:, :N_STEPS, :]
        zero = np.zeros((h.shape[0], 1, h.shape[2]))
        trades = np.abs(np.diff(np.concatenate([zero, h], axis=1), axis=1))
        notional = (trades * p).sum(axis=-1).mean(axis=0)  # (n_steps,)
        ax.plot(np.arange(N_STEPS), notional, marker="o", ms=3,
                color=color, label=arm)
    ax.set_xlabel("trading date $k$")
    ax.set_ylabel("mean notional traded")
    ax.set_yscale("log")
    ax.set_title("Extension 4 — where the strategies trade")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ext_ntb_turnover.png", dpi=150)
    plt.close(fig)


def run() -> None:
    ensure_dirs()
    if not JPATH.exists():
        raise SystemExit("run ext_ntb_5_3a_multiseed.py first")
    state = json.loads(JPATH.read_text())
    fig_convergence(state)
    fig_bands()
    fig_pnl_hist()
    fig_turnover()
    print("wrote fig_ext_ntb_{convergence,bands,pnl_hist,turnover}.png")


if __name__ == "__main__":
    run()
