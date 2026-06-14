"""Extension 1 budget sweep: architecture ranking vs training budget.

Extends ext_lstm_vs_feedforward_multiseed.py with (i) a sweep over
training budgets and (ii) a causal-attention Transformer as a fourth
architecture.  The headline finding of Extension 1 is that the
architecture ranking *flips* with the training budget -- shared-weight
recurrent cells dominate when data is scarce, the article's per-step
design wins at scale.  This script provides the live artefacts for
every budget point (the original small-budget run had been overwritten
by the full-scale rerun).

Same test bed as ext_lstm_vs_feedforward_multiseed.py: Heston,
eps = 0.01 proportional cost, 0.99-CVaR, sim seeds 701 (train) /
702 (test).  The (N=1e6, 40 epochs) results for the three original
architectures are imported from ext_1_multiseed.json if present
(identical protocol) so only the Transformer arm is re-run there.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_hedging.costs import ProportionalCost
from deep_hedging.markets import HestonParams
from deep_hedging.networks import (
    AttentionHedgingStrategy,
    HedgingStrategy,
    RecurrentHedgingStrategy,
)
from deep_hedging.risk_measures import CVaR
from deep_hedging.training import Evaluator, TrainConfig, Trainer

from _common import (
    FIGS,
    PATHS,
    TABLES,
    ensure_dirs,
    setup_call_features_and_prices,
    simulate_heston_with_var_swap,
    StopWatch,
    to_tensor,
)


HESTON = HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
K = 100.0
T = 30.0 / 365.0
N_STEPS = 30
N_TEST = 100_000
EPS = 0.01
BATCH = 1024
LR = 5e-3
SEEDS = [1, 7, 42, 101, 2026]
BUDGETS = [(100_000, 20), (300_000, 30), (1_000_000, 40)]
ARCHS = ("semi_recurrent", "lstm", "gru", "transformer")

JPATH = TABLES / "ext_1_budget_sweep.json"


def make_strategy(arch: str) -> torch.nn.Module:
    if arch == "semi_recurrent":
        return HedgingStrategy(n_steps=N_STEPS, feature_dim=2, d=2,
                               variant="semi_recurrent")
    if arch in ("lstm", "gru"):
        return RecurrentHedgingStrategy(n_steps=N_STEPS, feature_dim=2, d=2,
                                        hidden_size=32, cell_type=arch)
    if arch == "transformer":
        return AttentionHedgingStrategy(n_steps=N_STEPS, feature_dim=2, d=2)
    raise ValueError(arch)


def _budget_entry(state: dict, n_train: int, epochs: int) -> dict:
    for b in state["budgets"]:
        if b["n_train"] == n_train and b["epochs"] == epochs:
            return b
    b = {"n_train": n_train, "epochs": epochs,
         "runs_by_arch": {a: [] for a in ARCHS}}
    state["budgets"].append(b)
    return b


def _import_existing_full_scale(state: dict) -> None:
    """Merge the (1e6, 40) results of ext_1_multiseed.json (same protocol)."""
    src = TABLES / "ext_1_multiseed.json"
    if not src.exists():
        return
    d = json.loads(src.read_text())
    if d.get("n_train") != 1_000_000 or d.get("epochs") != 40:
        return
    b = _budget_entry(state, 1_000_000, 40)
    for arch in ("semi_recurrent", "lstm", "gru"):
        have = {r["seed"] for r in b["runs_by_arch"].get(arch, [])}
        for r in d.get("runs_by_arch", {}).get(arch, []):
            if r["seed"] not in have:
                b["runs_by_arch"].setdefault(arch, []).append(
                    {"seed": r["seed"], "p0": r["p0"], "cvar99": r["cvar99"],
                     "imported_from": "ext_1_multiseed.json"})


def _summarise(state: dict) -> None:
    for b in state["budgets"]:
        for arch, runs in b["runs_by_arch"].items():
            if not runs:
                continue
            p0s = np.array([r["p0"] for r in runs])
            b[f"{arch}_p0_mean"] = float(p0s.mean())
            b[f"{arch}_p0_std"] = float(p0s.std(ddof=1)) if len(p0s) > 1 else 0.0


def _write(state: dict) -> None:
    _summarise(state)
    JPATH.write_text(json.dumps(state, indent=2))


def make_figure(state: dict) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    colors = {"semi_recurrent": "tab:blue", "lstm": "tab:orange",
              "gru": "tab:green", "transformer": "tab:red"}
    for arch in ARCHS:
        ns, means, stds = [], [], []
        for b in sorted(state["budgets"], key=lambda x: x["n_train"]):
            if f"{arch}_p0_mean" in b:
                ns.append(b["n_train"])
                means.append(b[f"{arch}_p0_mean"])
                stds.append(b.get(f"{arch}_p0_std", 0.0))
        if ns:
            ax.errorbar(ns, means, yerr=stds, marker="o", capsize=3,
                        label=arch.replace("_", "-"), color=colors[arch])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("training paths $N$")
    ax.set_ylabel(r"$p_0^\theta$ (0.99-CVaR, $\epsilon=1\%$)")
    ax.set_title("Extension 1 — architecture ranking vs training budget")
    ax.legend()
    ax.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ext_1_budget_sweep.png", dpi=150)
    plt.close(fig)


def run() -> dict:
    ensure_dirs()
    state: dict = {"section": "ext1 budget sweep", "seeds": SEEDS,
                   "n_test": N_TEST, "budgets": []}
    if JPATH.exists():
        try:
            state = json.loads(JPATH.read_text())
        except Exception:
            pass
    _import_existing_full_scale(state)
    _write(state)

    with StopWatch("simulate common test set"):
        test_sim = simulate_heston_with_var_swap(
            HESTON, N_TEST, N_STEPS, T, seed=702, cache_dir=PATHS)
    feat_te, price_te, payoff_te = setup_call_features_and_prices(test_sim, K)
    fe = to_tensor(feat_te); pe = to_tensor(price_te); ze = to_tensor(payoff_te)
    cost = ProportionalCost(epsilon=EPS)
    evaluator = Evaluator(device="cpu")

    for n_train, epochs in BUDGETS:
        b = _budget_entry(state, n_train, epochs)
        todo = [(a, s) for a in ARCHS for s in SEEDS
                if s not in {r["seed"] for r in b["runs_by_arch"].get(a, [])}]
        if not todo:
            print(f"[budget N={n_train:,}] complete (skipped)")
            continue
        with StopWatch(f"[budget N={n_train:,}] simulate train paths"):
            train_sim = simulate_heston_with_var_swap(
                HESTON, n_train, N_STEPS, T, seed=701, cache_dir=PATHS)
        feat_tr, price_tr, payoff_tr = setup_call_features_and_prices(train_sim, K)
        ft = to_tensor(feat_tr); pt = to_tensor(price_tr); zt = to_tensor(payoff_tr)
        del train_sim, feat_tr, price_tr, payoff_tr

        for arch, s in todo:
            torch.manual_seed(s)
            strat = make_strategy(arch)
            risk = CVaR(alpha=0.99)
            cfg = TrainConfig(n_epochs=epochs, batch_size=BATCH, lr=LR,
                              device="cpu", seed=s, progress=False, log_every=0)
            with StopWatch(f"  N={n_train:,} {arch} seed {s}"):
                Trainer(strat, risk, cost, cfg).fit(ft, pt, zt)
            rep = evaluator.evaluate(strat, fe, pe, ze, cost, risk_measure=risk)
            b["runs_by_arch"].setdefault(arch, []).append(
                {"seed": s, "p0": rep.summary["risk"],
                 "cvar99": rep.summary["cvar_0.99"]})
            print(f"    p0 = {rep.summary['risk']:.4f}")
            _write(state)  # durable per-run checkpoint

    _write(state)
    make_figure(state)
    print("\nSummary (p0 mean ± std):")
    for b in sorted(state["budgets"], key=lambda x: x["n_train"]):
        parts = [f"N={b['n_train']:,}/{b['epochs']}ep"]
        for arch in ARCHS:
            if f"{arch}_p0_mean" in b:
                parts.append(f"{arch}={b[f'{arch}_p0_mean']:.2f}±{b[f'{arch}_p0_std']:.2f}")
        print("  " + "  ".join(parts))
    return state


if __name__ == "__main__":
    run()
