"""Experiment 5.3b — Asymptotic price-asymptotics under proportional cost.

Reproduces Figures 10 and 11 of Buehler, Gonon, Teichmann & Wood (2019).

Whalley-Wilmott (1997) showed that the utility-indifference price under
small proportional transaction cost eps satisfies, as eps -> 0,

    p_eps - p_0  =  O( eps^{2/3} ).

We verify this numerically by training the deep-hedge under a sequence of
transaction-cost levels and regressing  log(p_eps - p_0)  on  log(eps).

Notes on the cost grid:
    The article writes "eps_i = 2^{-i+5} for i = 1, ..., 5", which gives
    eps in {16, 8, 4, 2, 1}.  This is clearly inconsistent with Figures 10
    and 11 where log(eps) in roughly [-7, -4.3], so eps in [10^{-3}, 10^{-2}].
    The intended grid is eps_i = 2^{-(i+5)}, i.e. eps in {2^-6, ..., 2^-10};
    we use this corrected sequence and re-evaluate the slope.  The
    physical observable is the 2/3 exponent, which is invariant under any
    rescaling of the eps grid.
"""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import torch

from deep_hedging.benchmarks import (
    HestonFourierParams,
    heston_call_price,
)
from deep_hedging.costs import ProportionalCost
from deep_hedging.markets import (
    BlackScholesParams,
    BlackScholesSimulator,
    HestonParams,
    bs_call_price,
)
from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import EntropicRisk
from deep_hedging.training import Trainer, TrainConfig, Evaluator

from _common import (
    ensure_dirs,
    PATHS,
    FIGS,
    TABLES,
    save_table,
    setup_call_features_and_prices,
    simulate_heston_with_var_swap,
    StopWatch,
    to_tensor,
)


EPSILONS = [2.0 ** (-(i + 5)) for i in range(1, 6)]  # ~ 0.0156, 0.0078, ..., 0.000977
LAMBDA_EXPU = 1.0
N_TRAIN = 1_500_000      # article-scale push: large N to drive warm-start residual to 0
N_TEST = 200_000
PRETRAIN_EPOCHS = 500    # very long warm-start for Heston
EPOCHS = 80
BATCH = 1024
LR_PRETRAIN = 5e-4        # raised 10x: prior 5e-5 did not converge in 500 epochs
LR = 5e-4
GRAD_CLIP = 0.5
DEVICE = "cpu"
SEED_BASE = 31


def pretrain_entropic(
    feat_t, price_t, payoff_t, *,
    variant="simpler", feature_dim=2, d=2, seed=0,
):
    """Warm-start: train the hedging strategy at zero cost first."""
    torch.manual_seed(seed)
    strategy = HedgingStrategy(
        n_steps=feat_t.shape[1],
        feature_dim=feature_dim,
        d=d,
        variant=variant,
        normalisation="batch",
    )
    risk = EntropicRisk(LAMBDA_EXPU)
    from deep_hedging.costs import NoCost
    cost = NoCost()
    cfg = TrainConfig(
        n_epochs=PRETRAIN_EPOCHS,
        batch_size=BATCH,
        lr=LR_PRETRAIN,
        device=DEVICE,
        seed=seed,
        progress=False,
        log_every=20,
        grad_clip=GRAD_CLIP,
    )
    trainer = Trainer(strategy, risk, cost, cfg)
    trainer.fit(feat_t, price_t, payoff_t)
    return strategy, risk


def finetune_entropic(
    strategy, risk, feat_t, price_t, payoff_t, eps_cost, *, seed=0,
):
    """Fine-tune the strategy with a non-zero proportional cost."""
    cost = ProportionalCost(epsilon=eps_cost)
    cfg = TrainConfig(
        n_epochs=EPOCHS,
        batch_size=BATCH,
        lr=LR,
        device=DEVICE,
        seed=seed,
        progress=False,
        log_every=10,
        grad_clip=GRAD_CLIP,
    )
    trainer = Trainer(strategy, risk, cost, cfg)
    trainer.fit(feat_t, price_t, payoff_t)
    return strategy, risk, cost, trainer


def train_entropic(
    feat_t, price_t, payoff_t, eps_cost, *,
    variant="simpler", feature_dim=2, d=2, seed=0,
):
    """Train from cold start (legacy)."""
    torch.manual_seed(seed)
    strategy = HedgingStrategy(
        n_steps=feat_t.shape[1],
        feature_dim=feature_dim,
        d=d,
        variant=variant,
        normalisation="batch",
    )
    risk = EntropicRisk(LAMBDA_EXPU)
    cost = ProportionalCost(epsilon=eps_cost)
    cfg = TrainConfig(
        n_epochs=PRETRAIN_EPOCHS,
        batch_size=BATCH,
        lr=LR,
        device=DEVICE,
        seed=seed,
        progress=False,
        log_every=20,
        grad_clip=GRAD_CLIP,
    )
    trainer = Trainer(strategy, risk, cost, cfg)
    trainer.fit(feat_t, price_t, payoff_t)
    return strategy, risk, cost, trainer


# ----------------- Black-Scholes case ---------------------------------------

def _bs_case() -> dict:
    print("\n[BS] convergence test")
    s0, sigma, K, T = 100.0, 0.2, 100.0, 30.0 / 365.0
    n_steps = 30
    bs_params = BlackScholesParams(s0=s0, sigma=sigma)

    with StopWatch("simulate BS"):
        sim = BlackScholesSimulator(bs_params)
        out_train = sim.simulate(N_TRAIN, n_steps, T, seed=SEED_BASE)
        out_test = sim.simulate(N_TEST, n_steps, T, seed=SEED_BASE + 1)

    feat_train = np.log(out_train["S"][:, :-1])[..., None]
    feat_test = np.log(out_test["S"][:, :-1])[..., None]
    price_train = out_train["S"][..., None]
    price_test = out_test["S"][..., None]
    payoff_train = np.maximum(out_train["S"][:, -1] - K, 0.0)
    payoff_test = np.maximum(out_test["S"][:, -1] - K, 0.0)
    q_bs = float(bs_call_price(s0, K, T, sigma))
    print(f"  BS price q = {q_bs:.6f}")

    feat_train_t = to_tensor(feat_train)
    feat_test_t = to_tensor(feat_test)
    price_train_t = to_tensor(price_train)
    price_test_t = to_tensor(price_test)
    payoff_train_t = to_tensor(payoff_train)
    payoff_test_t = to_tensor(payoff_test)

    evaluator = Evaluator(device=DEVICE)

    # Warm start: train at zero cost first
    with StopWatch("BS warm-start (no cost)"):
        strategy_init, risk_init = pretrain_entropic(
            feat_train_t, price_train_t, payoff_train_t,
            variant="simpler", feature_dim=1, d=1, seed=42,
        )
        rep0 = evaluator.evaluate(
            strategy_init, feat_test_t, price_test_t, payoff_test_t,
            __import__("deep_hedging.costs", fromlist=["NoCost"]).NoCost(),
            risk_measure=risk_init,
        )
        p0_value = rep0.summary["risk"]
        print(f"  warm-start p_0 = {p0_value:.4f}  (BS price q = {q_bs:.4f})")

    p_eps_minus_p0 = []
    p_eps_values = []
    epsilons_kept = []
    p_eps_minus_p0_kept = []
    dropped = []
    import copy
    for i, eps in enumerate(EPSILONS):
        with StopWatch(f"BS fine-tune eps={eps:.5f}"):
            strat = copy.deepcopy(strategy_init)
            risk = copy.deepcopy(risk_init)
            strat, risk, cost, _ = finetune_entropic(
                strat, risk, feat_train_t, price_train_t, payoff_train_t, eps,
                seed=10 + i,
            )
        rep = evaluator.evaluate(
            strat, feat_test_t, price_test_t, payoff_test_t, cost, risk_measure=risk
        )
        p_eps = rep.summary["risk"]
        p_eps_values.append(p_eps)
        diff = p_eps - p0_value
        p_eps_minus_p0.append(diff)
        if diff > 0:
            epsilons_kept.append(eps)
            p_eps_minus_p0_kept.append(diff)
        else:
            dropped.append({"eps": float(eps), "diff": float(diff)})
            print(f"  WARN: p_eps - p_0 = {diff:.6f} <= 0 at eps={eps:.6g}, dropping from regression")
        print(f"  eps={eps:.6f}  p_eps={p_eps:.6f}  delta={diff:.6f}")

    if len(epsilons_kept) >= 3:
        x_kept = np.log(np.array(epsilons_kept))
        y_kept = np.log(np.array(p_eps_minus_p0_kept))
        slope, intercept = np.polyfit(x_kept, y_kept, 1)
        slope = float(slope); intercept = float(intercept)
    else:
        x_kept = np.array([])
        y_kept = np.array([])
        slope = float("nan")
        intercept = float("nan")
        print(f"  WARN: only {len(epsilons_kept)} positive points; slope set to NaN")
    print(f"  BS slope = {slope:.4f}  (target ~ 0.67); kept {len(epsilons_kept)}/{len(EPSILONS)} points")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    if len(epsilons_kept) >= 1:
        ax.scatter(x_kept, y_kept, color="C3", label="empirical (kept)")
    if dropped:
        ax.scatter(
            [np.log(d["eps"]) for d in dropped],
            [np.log(abs(d["diff"]) + 1e-12) for d in dropped],
            color="0.6", marker="x", label="dropped (p_eps<=p_0)",
        )
    if not math.isnan(slope):
        xx = np.linspace(np.log(min(EPSILONS)) - 0.2, np.log(max(EPSILONS)) + 0.2, 50)
        ax.plot(xx, intercept + slope * xx, color="C0", linestyle="--",
                label=f"linear fit (slope={slope:.3f})")
    ax.set_xlabel(r"$\log\,\varepsilon$")
    ax.set_ylabel(r"$\log\,(p_\varepsilon - p_0)$")
    ax.set_title(f"BS model: convergence rate ≈ {slope:.3f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "fig_5_3_convergence_bs.png", dpi=150)
    plt.close(fig)

    return {
        "model": "BS",
        "q": q_bs,
        "p_0_warm": p0_value,
        "epsilons": list(EPSILONS),
        "p_eps": p_eps_values,
        "diff_p_eps_p0": p_eps_minus_p0,
        "epsilons_kept": list(epsilons_kept),
        "diff_p_eps_p0_kept": list(p_eps_minus_p0_kept),
        "dropped_points": dropped,
        "slope": slope,
        "intercept": intercept,
    }


# ----------------- Heston case ----------------------------------------------

def _heston_case() -> dict:
    print("\n[Heston] convergence test")
    p = HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
    K = 100.0
    T = 30.0 / 365.0
    n_steps = 30

    with StopWatch("simulate Heston"):
        train_sim = simulate_heston_with_var_swap(
            p, N_TRAIN, n_steps, T, seed=SEED_BASE + 5, cache_dir=PATHS
        )
        test_sim = simulate_heston_with_var_swap(
            p, N_TEST, n_steps, T, seed=SEED_BASE + 6, cache_dir=PATHS
        )

    feat_train, price_train, payoff_train = setup_call_features_and_prices(
        train_sim, K, feature_kind="logS_V", include_var_swap=True
    )
    feat_test, price_test, payoff_test = setup_call_features_and_prices(
        test_sim, K, feature_kind="logS_V", include_var_swap=True
    )
    q_heston = float(
        heston_call_price(
            np.array([p.s0]),
            np.array([p.v0]),
            K, T,
            HestonFourierParams(alpha=p.alpha, b=p.b, sigma=p.sigma, rho=p.rho),
        ).item()
    )
    print(f"  Heston price q = {q_heston:.6f}")

    feat_train_t = to_tensor(feat_train)
    feat_test_t = to_tensor(feat_test)
    price_train_t = to_tensor(price_train)
    price_test_t = to_tensor(price_test)
    payoff_train_t = to_tensor(payoff_train)
    payoff_test_t = to_tensor(payoff_test)

    evaluator = Evaluator(device=DEVICE)

    with StopWatch("Heston warm-start (no cost)"):
        strategy_init, risk_init = pretrain_entropic(
            feat_train_t, price_train_t, payoff_train_t,
            variant="simpler", feature_dim=2, d=2, seed=43,
        )
        rep0 = evaluator.evaluate(
            strategy_init, feat_test_t, price_test_t, payoff_test_t,
            __import__("deep_hedging.costs", fromlist=["NoCost"]).NoCost(),
            risk_measure=risk_init,
        )
        p0_value = rep0.summary["risk"]
        print(f"  warm-start p_0 = {p0_value:.4f}  (Heston price q = {q_heston:.4f})")

    p_eps_minus_p0 = []
    p_eps_values = []
    epsilons_kept = []
    p_eps_minus_p0_kept = []
    dropped = []
    import copy
    for i, eps in enumerate(EPSILONS):
        with StopWatch(f"Heston fine-tune eps={eps:.5f}"):
            strat = copy.deepcopy(strategy_init)
            risk = copy.deepcopy(risk_init)
            strat, risk, cost, _ = finetune_entropic(
                strat, risk, feat_train_t, price_train_t, payoff_train_t, eps,
                seed=20 + i,
            )
        rep = evaluator.evaluate(
            strat, feat_test_t, price_test_t, payoff_test_t, cost, risk_measure=risk
        )
        p_eps = rep.summary["risk"]
        p_eps_values.append(p_eps)
        diff = p_eps - p0_value
        p_eps_minus_p0.append(diff)
        if diff > 0:
            epsilons_kept.append(eps)
            p_eps_minus_p0_kept.append(diff)
        else:
            dropped.append({"eps": float(eps), "diff": float(diff)})
            print(f"  WARN: p_eps - p_0 = {diff:.6f} <= 0 at eps={eps:.6g}, dropping from regression")
        print(f"  eps={eps:.6f}  p_eps={p_eps:.6f}  delta={diff:.6f}")

    if len(epsilons_kept) >= 3:
        x_kept = np.log(np.array(epsilons_kept))
        y_kept = np.log(np.array(p_eps_minus_p0_kept))
        slope, intercept = np.polyfit(x_kept, y_kept, 1)
        slope = float(slope); intercept = float(intercept)
    else:
        x_kept = np.array([])
        y_kept = np.array([])
        slope = float("nan")
        intercept = float("nan")
        print(f"  WARN: only {len(epsilons_kept)} positive points; slope set to NaN")
    print(f"  Heston slope = {slope:.4f}  (target ~ 0.67); kept {len(epsilons_kept)}/{len(EPSILONS)} points")

    fig, ax = plt.subplots(figsize=(6.5, 4))
    if len(epsilons_kept) >= 1:
        ax.scatter(x_kept, y_kept, color="C3", label="empirical (kept)")
    if dropped:
        ax.scatter(
            [np.log(d["eps"]) for d in dropped],
            [np.log(abs(d["diff"]) + 1e-12) for d in dropped],
            color="0.6", marker="x", label="dropped (p_eps<=p_0)",
        )
    if not math.isnan(slope):
        xx = np.linspace(np.log(min(EPSILONS)) - 0.2, np.log(max(EPSILONS)) + 0.2, 50)
        ax.plot(xx, intercept + slope * xx, color="C0", linestyle="--",
                label=f"linear fit (slope={slope:.3f})")
    ax.set_xlabel(r"$\log\,\varepsilon$")
    ax.set_ylabel(r"$\log\,(p_\varepsilon - p_0)$")
    ax.set_title(f"Heston model: convergence rate ≈ {slope:.3f}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "fig_5_3_convergence_heston.png", dpi=150)
    plt.close(fig)

    return {
        "model": "Heston",
        "q": q_heston,
        "p_0_warm": p0_value,
        "epsilons": list(EPSILONS),
        "p_eps": p_eps_values,
        "diff_p_eps_p0": p_eps_minus_p0,
        "epsilons_kept": list(epsilons_kept),
        "diff_p_eps_p0_kept": list(p_eps_minus_p0_kept),
        "dropped_points": dropped,
        "slope": slope,
        "intercept": intercept,
    }


def run() -> dict:
    ensure_dirs()
    bs = _bs_case()
    he = _heston_case()
    save_table(TABLES / "exp_5_3_convergence.json", {"bs": bs, "heston": he})
    return {"bs": bs, "heston": he}


if __name__ == "__main__":
    out = run()
    for model, t in out.items():
        print(f"{model}: slope={t['slope']:.4f}, q={t['q']:.4f}")
