"""Experiment 5.3 — Heston with proportional transaction costs.

Reproduces Figures 5, 6, 7 of Buehler, Gonon, Teichmann & Wood (2019).

Setup:
    - Heston parameters as in Section 5.2
    - Z = (S^1_T - K)^+, K = 100, T = 30/365
    - Proportional cost c_k(n) = sum_i eps^i * S_k^i * |n^i|, eps = 0.01
    - Two hedging instruments (spot + variance swap)
    - alpha=0.5 CVaR and alpha=0.99 CVaR

To converge alpha=0.99 CVaR within a tractable training budget we use a
two-phase schedule: a no-cost warm-start (alpha=0.5 CVaR, smaller LR) that
brings the strategy close to the optimal frictionless hedge, then a
fine-tuning phase with the actual cost and risk measure.
"""
from __future__ import annotations

import copy
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from deep_hedging.costs import NoCost, ProportionalCost
from deep_hedging.markets import HestonParams
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import CVaR
from deep_hedging.training import Trainer, TrainConfig, Evaluator

from _common import (
    ensure_dirs,
    PATHS,
    FIGS,
    TABLES,
    plot_hedging_error_histogram,
    save_table,
    setup_call_features_and_prices,
    simulate_heston_with_var_swap,
    StopWatch,
    to_tensor,
)


HESTON = HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
K = 100.0
T = 30.0 / 365.0
N_STEPS = 30
N_TRAIN = 2_000_000   # tractable at 100+200 epochs (~3.5h)
N_TEST = 200_000
EPS = 0.01
SEED_TRAIN = 11
SEED_TEST = 12

PRETRAIN_EPOCHS = 100
FINETUNE_EPOCHS = 200
BATCH = 1024
LR_PRETRAIN = 5e-3
LR_FINETUNE = 5e-4
GRAD_CLIP = 0.3
DEVICE = "cpu"


def _make_strategy(variant: str) -> HedgingStrategy:
    return HedgingStrategy(
        n_steps=N_STEPS,
        feature_dim=2,
        d=2,
        variant=variant,
        normalisation="batch",
    )


def pretrain_no_cost(
    strategy: HedgingStrategy,
    risk: torch.nn.Module,
    feat_t: torch.Tensor,
    price_t: torch.Tensor,
    payoff_t: torch.Tensor,
    seed: int,
) -> None:
    """Warm-start the strategy on the frictionless market."""
    cfg = TrainConfig(
        n_epochs=PRETRAIN_EPOCHS,
        batch_size=BATCH,
        lr=LR_PRETRAIN,
        device=DEVICE,
        seed=seed,
        progress=False,
        log_every=10,
        grad_clip=GRAD_CLIP,
    )
    Trainer(strategy, risk, NoCost(), cfg).fit(feat_t, price_t, payoff_t)


def finetune_with_cost(
    strategy: HedgingStrategy,
    risk: torch.nn.Module,
    cost: torch.nn.Module,
    feat_t: torch.Tensor,
    price_t: torch.Tensor,
    payoff_t: torch.Tensor,
    seed: int,
) -> None:
    cfg = TrainConfig(
        n_epochs=FINETUNE_EPOCHS,
        batch_size=BATCH,
        lr=LR_FINETUNE,
        device=DEVICE,
        seed=seed,
        progress=False,
        log_every=10,
        grad_clip=GRAD_CLIP,
    )
    Trainer(strategy, risk, cost, cfg).fit(feat_t, price_t, payoff_t)


def run() -> dict:
    ensure_dirs()
    print(f"Section 5.3a: Heston with proportional costs eps={EPS}")
    print(f"  N_train = {N_TRAIN}, N_test = {N_TEST}")
    print(f"  Pretrain: {PRETRAIN_EPOCHS} epochs (no cost); Fine-tune: {FINETUNE_EPOCHS} epochs (cost+target alpha)")

    with StopWatch("simulate train/test"):
        train_sim = simulate_heston_with_var_swap(
            HESTON, N_TRAIN, N_STEPS, T, seed=SEED_TRAIN, cache_dir=PATHS
        )
        test_sim = simulate_heston_with_var_swap(
            HESTON, N_TEST, N_STEPS, T, seed=SEED_TEST, cache_dir=PATHS
        )

    feat_train, price_train, payoff_train = setup_call_features_and_prices(
        train_sim, K, feature_kind="logS_V", include_var_swap=True
    )
    feat_test, price_test, payoff_test = setup_call_features_and_prices(
        test_sim, K, feature_kind="logS_V", include_var_swap=True
    )
    q_value = float(np.mean(payoff_test))
    print(f"  Risk-neutral price q (MC) = {q_value:.4f}")

    feat_train_t = to_tensor(feat_train)
    feat_test_t = to_tensor(feat_test)
    price_train_t = to_tensor(price_train)
    price_test_t = to_tensor(price_test)
    payoff_train_t = to_tensor(payoff_train)
    payoff_test_t = to_tensor(payoff_test)

    evaluator = Evaluator(device=DEVICE)
    cost_eps = ProportionalCost(epsilon=EPS)

    # --- shared warm-start backbone (variant by variant) ---
    print("\n[warm-start backbones, no cost, alpha=0.5]")
    backbones: dict[str, HedgingStrategy] = {}
    for variant in ("simpler", "semi_recurrent"):
        torch.manual_seed(0)
        backbone = _make_strategy(variant)
        with StopWatch(f"  warm-start {variant}"):
            pretrain_no_cost(
                backbone, CVaR(alpha=0.5),
                feat_train_t, price_train_t, payoff_train_t, seed=0,
            )
        backbones[variant] = backbone

    # --- [A] alpha=0.99 CVaR: recurrent vs simpler (Figure 5 of paper) ---
    print("\n[A] alpha=0.99 CVaR, recurrent vs simpler (Figure 5)")
    rec_strategy = copy.deepcopy(backbones["semi_recurrent"])
    rec_risk = CVaR(alpha=0.99)
    with StopWatch("  fine-tune recurrent (alpha=0.99)"):
        finetune_with_cost(rec_strategy, rec_risk, cost_eps,
                           feat_train_t, price_train_t, payoff_train_t, seed=1)
    rep_rec = evaluator.evaluate(
        rec_strategy, feat_test_t, price_test_t, payoff_test_t,
        cost_eps, risk_measure=rec_risk,
    )
    p0_rec_99 = rep_rec.summary["risk"]

    simp_strategy = copy.deepcopy(backbones["simpler"])
    simp_risk = CVaR(alpha=0.99)
    with StopWatch("  fine-tune simpler (alpha=0.99)"):
        finetune_with_cost(simp_strategy, simp_risk, cost_eps,
                           feat_train_t, price_train_t, payoff_train_t, seed=2)
    rep_simp = evaluator.evaluate(
        simp_strategy, feat_test_t, price_test_t, payoff_test_t,
        cost_eps, risk_measure=simp_risk,
    )
    p0_simp_99 = rep_simp.summary["risk"]

    print(f"  p_0^theta (recurrent 0.99-CVaR) = {p0_rec_99:.4f}")
    print(f"  p_0^theta (simpler   0.99-CVaR) = {p0_simp_99:.4f}")

    # Pick a histogram x-range that contains both architectures' bulk
    pnls_a = {
        "recurrent": (rep_rec.pnl + p0_rec_99).numpy(),
        "simpler": (rep_simp.pnl + p0_simp_99).numpy(),
    }
    lo_a = float(min(np.percentile(p, 1) for p in pnls_a.values()))
    hi_a = float(max(np.percentile(p, 99) for p in pnls_a.values()))
    pad = max(0.5, 0.1 * (hi_a - lo_a))
    plot_hedging_error_histogram(
        pnls_a,
        title=f"Section 5.3 — Recurrent vs simpler (eps={EPS}, 0.99-CVaR)",
        out_path=FIGS / "fig_5_3_recurrent_vs_simpler_costs.png",
        bins=80,
        xlim=(lo_a - pad, hi_a + pad),
        annotate={
            "p_0^theta (rec)": f"{p0_rec_99:.4f}",
            "p_0^theta (simp)": f"{p0_simp_99:.4f}",
            "CVaR_0.99 (rec)": f"{rep_rec.summary['cvar_0.99']:+.4f}",
            "CVaR_0.99 (simp)": f"{rep_simp.summary['cvar_0.99']:+.4f}",
        },
    )

    # --- [B] semi-recurrent, alpha=0.5 vs alpha=0.99 (Figures 6 / 7) ---
    print("\n[B] semi-recurrent, alpha=0.5 vs alpha=0.99 (Figures 6 & 7)")
    strat_05 = copy.deepcopy(backbones["semi_recurrent"])
    risk_05 = CVaR(alpha=0.5)
    with StopWatch("  fine-tune semi-recurrent (alpha=0.5)"):
        finetune_with_cost(strat_05, risk_05, cost_eps,
                           feat_train_t, price_train_t, payoff_train_t, seed=3)
    rep_05 = evaluator.evaluate(
        strat_05, feat_test_t, price_test_t, payoff_test_t,
        cost_eps, risk_measure=risk_05,
    )
    p0_05 = rep_05.summary["risk"]
    print(f"  p_0^theta (semi-recurrent 0.5-CVaR)  = {p0_05:.4f}")
    print(f"  p_0^theta (semi-recurrent 0.99-CVaR) = {p0_rec_99:.4f}  (reused from [A])")

    pnls_b = {
        "0.99-CVaR": (rep_rec.pnl + p0_rec_99).numpy(),
        "0.5-CVaR": (rep_05.pnl + p0_05).numpy(),
    }
    lo_b = float(min(np.percentile(p, 1) for p in pnls_b.values()))
    hi_b = float(max(np.percentile(p, 99) for p in pnls_b.values()))
    pad_b = max(0.5, 0.1 * (hi_b - lo_b))
    plot_hedging_error_histogram(
        pnls_b,
        title=f"Section 5.3 — risk preference (eps={EPS}), priced at p_0^theta",
        out_path=FIGS / "fig_5_3_alpha05_vs_alpha099_at_p0.png",
        bins=80,
        xlim=(lo_b - pad_b, hi_b + pad_b),
        annotate={
            "p_0^theta (0.5)": f"{p0_05:.4f}",
            "p_0^theta (0.99)": f"{p0_rec_99:.4f}",
            "CVaR_0.5 (0.5)": f"{rep_05.summary['cvar_0.50']:+.4f}",
            "CVaR_0.5 (0.99)": f"{rep_rec.summary['cvar_0.50']:+.4f}",
        },
    )

    plot_hedging_error_histogram(
        {
            "0.99-CVaR": (rep_rec.pnl + q_value).numpy(),
            "0.5-CVaR": (rep_05.pnl + q_value).numpy(),
        },
        title=f"Section 5.3 — same as Fig.6 but centred at q={q_value:.3f}",
        out_path=FIGS / "fig_5_3_alpha05_vs_alpha099_at_q.png",
        bins=80,
        xlim=(-3.0, 3.0),
        annotate={
            "Mean (0.5)": f"{rep_05.summary['mean']:+.4f}",
            "Mean (0.99)": f"{rep_rec.summary['mean']:+.4f}",
            "CVaR_0.99 (0.5)": f"{rep_05.summary['cvar_0.99']:+.4f}",
            "CVaR_0.99 (0.99)": f"{rep_rec.summary['cvar_0.99']:+.4f}",
        },
    )

    table = {
        "section": "5.3a",
        "epsilon": EPS,
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "q_mc": q_value,
        "pretrain_epochs": PRETRAIN_EPOCHS,
        "finetune_epochs": FINETUNE_EPOCHS,
        "lr_pretrain": LR_PRETRAIN,
        "lr_finetune": LR_FINETUNE,
        "grad_clip": GRAD_CLIP,
        "p0_recurrent_alpha099": p0_rec_99,
        "p0_simpler_alpha099": p0_simp_99,
        "p0_recurrent_alpha050": p0_05,
        "mean_pnl_recurrent_alpha099": rep_rec.summary["mean"],
        "mean_pnl_simpler_alpha099": rep_simp.summary["mean"],
        "mean_pnl_recurrent_alpha050": rep_05.summary["mean"],
        "cvar99_recurrent_alpha099": rep_rec.summary["cvar_0.99"],
        "cvar99_simpler_alpha099": rep_simp.summary["cvar_0.99"],
        "cvar99_recurrent_alpha050": rep_05.summary["cvar_0.99"],
        "cvar50_recurrent_alpha099": rep_rec.summary["cvar_0.50"],
        "cvar50_recurrent_alpha050": rep_05.summary["cvar_0.50"],
        "mse_recurrent_alpha099": rep_rec.summary["mse"],
        "mse_simpler_alpha099": rep_simp.summary["mse"],
        "mse_recurrent_alpha050": rep_05.summary["mse"],
        "batch": BATCH,
    }
    save_table(TABLES / "exp_5_3_transaction_costs.json", table)
    print("Section 5.3 done.")
    return table


if __name__ == "__main__":
    table = run()
    for k, v in table.items():
        print(f"  {k}: {v}")
