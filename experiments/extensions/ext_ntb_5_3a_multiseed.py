"""Extension 4 — No-Transaction Band Network on the Section-5.3a test bed.

Imaki et al. (2023) prove (their Prop. 4.1) that the optimal hedge
under proportional costs is a band strategy for smooth utilities, and
show that making the band explicit in the architecture removes the
"action dependence" that slows vanilla deep hedging to a crawl under
transaction costs.  Their experiments stop at d = 1 (Black-Scholes,
single instrument); the multi-instrument case is flagged as an open
problem in their conclusion.

This experiment runs the NTB on OUR open problem: the Section-5.3a
setting (Heston, d = 2: spot + variance swap, 0.99-CVaR, eps = 1%
proportional cost), against the article-protocol baseline (per-step
"simpler" network with a two-phase warm-start).  Three properties of
the comparison:

* equal gradient-step budget: NTB trains cold for as many epochs as
  the baseline's warm-start + fine-tune combined;
* both arms record an out-of-sample validation trajectory every epoch
  (the convergence-speed claim of the NTB paper is about *trajectories*,
  not endpoints);
* any feasible strategy's trained objective is an UPPER bound on the
  true indifference price, so whichever arm trains lower has provably
  found the better hedge.  Caveat for the report: CVaR is not twice
  differentiable, so Prop. 4.1 does not strictly cover this objective
  -- the band class is a restriction of the strategy space.

Default scale: N = 5e5, 60+80 epochs (baseline) / 140 epochs (NTB).
``--publication``: N = 1.5e6, 100+200 / 300 epochs.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_hedging.costs import NoCost, ProportionalCost
from deep_hedging.markets import HestonParams
from deep_hedging.networks import HedgingStrategy, NoTransactionBandStrategy
from deep_hedging.risk_measures import CVaR
from deep_hedging.training import Evaluator, TrainConfig, Trainer

from _common import (
    MODELS,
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
N_TEST = 200_000
N_VAL = 50_000
EPS = 0.01
BATCH = 1024
GRAD_CLIP = 0.3
SEEDS = [1, 7, 42, 101, 2026]

JPATH = TABLES / "ext_ntb_5_3a_multiseed.json"
PNL_DIR = TABLES / "pnl"


def run(publication: bool = False) -> dict:
    ensure_dirs()
    PNL_DIR.mkdir(parents=True, exist_ok=True)
    if publication:
        n_train, warm_ep, fine_ep = 1_500_000, 100, 200
    else:
        n_train, warm_ep, fine_ep = 500_000, 60, 80
    ntb_ep = warm_ep + fine_ep
    print(f"ext-NTB 5.3a: N={n_train:,}, baseline {warm_ep}+{fine_ep} ep, "
          f"NTB {ntb_ep} ep, {len(SEEDS)} seeds")

    with StopWatch("simulate train/val/test"):
        train_sim = simulate_heston_with_var_swap(
            HESTON, n_train, N_STEPS, T, seed=11, cache_dir=PATHS)
        test_sim = simulate_heston_with_var_swap(
            HESTON, N_TEST, N_STEPS, T, seed=12, cache_dir=PATHS)
        val_sim = simulate_heston_with_var_swap(
            HESTON, N_VAL, N_STEPS, T, seed=13, cache_dir=PATHS)

    feat_tr, price_tr, payoff_tr = setup_call_features_and_prices(train_sim, K)
    feat_te, price_te, payoff_te = setup_call_features_and_prices(test_sim, K)
    feat_va, price_va, payoff_va = setup_call_features_and_prices(val_sim, K)
    ft, pt, zt = to_tensor(feat_tr), to_tensor(price_tr), to_tensor(payoff_tr)
    fe, pe, ze = to_tensor(feat_te), to_tensor(price_te), to_tensor(payoff_te)
    validation = {"features": to_tensor(feat_va), "prices": to_tensor(price_va),
                  "payoff": to_tensor(payoff_va)}
    q_value = float(np.mean(payoff_te))
    cost = ProportionalCost(epsilon=EPS)
    evaluator = Evaluator(device="cpu")

    state: dict = {
        "section": "ext NTB 5.3a multi-seed",
        "q_mc": q_value,
        "n_train": n_train,
        "n_test": N_TEST,
        "n_val": N_VAL,
        "baseline_epochs": [warm_ep, fine_ep],
        "ntb_epochs": ntb_ep,
        "batch": BATCH,
        "grad_clip": GRAD_CLIP,
        "seeds": SEEDS,
        "runs": {"ntb": [], "baseline": []},
    }
    if JPATH.exists():
        try:
            prev = json.loads(JPATH.read_text())
            if prev.get("n_train") == n_train:
                state["runs"] = prev.get("runs", state["runs"])
        except Exception:
            pass

    def write_state() -> dict:
        for arm in ("ntb", "baseline"):
            runs = state["runs"][arm]
            if runs:
                p0s = np.array([r["p0"] for r in runs])
                state[f"{arm}_p0_mean"] = float(p0s.mean())
                state[f"{arm}_p0_std"] = float(p0s.std(ddof=1)) if len(p0s) > 1 else 0.0
                state[f"{arm}_p0_median"] = float(np.median(p0s))
        JPATH.write_text(json.dumps(state, indent=2))
        return state

    def turnover(holdings: torch.Tensor) -> list[float]:
        """Per-instrument notional turnover, mean over paths."""
        h = holdings.numpy()
        p = pe.numpy()[:, : h.shape[1], :]
        zero = np.zeros((h.shape[0], 1, h.shape[2]))
        trades = np.abs(np.diff(np.concatenate([zero, h], axis=1), axis=1))
        return [float(x) for x in (trades * p).sum(axis=1).mean(axis=0)]

    for s in SEEDS:
        done = {arm: {r["seed"] for r in state["runs"][arm]} for arm in state["runs"]}

        # ----- arm (a): NTB, cold start, single phase ------------------------
        if s not in done["ntb"]:
            torch.manual_seed(s)
            ntb = NoTransactionBandStrategy(
                n_steps=N_STEPS, feature_dim=2, d=2, band_center="free",
                normalisation="batch",
            )
            risk = CVaR(alpha=0.99)
            cfg = TrainConfig(n_epochs=ntb_ep, batch_size=BATCH, lr=5e-3,
                              device="cpu", seed=s, progress=False,
                              log_every=0, grad_clip=GRAD_CLIP)
            with StopWatch(f"[seed {s}] NTB cold ({ntb_ep} ep)"):
                hist = Trainer(ntb, risk, cost, cfg).fit(ft, pt, zt,
                                                         validation=validation)
            rep = evaluator.evaluate(ntb, fe, pe, ze, cost, risk_measure=risk)
            torch.save({"strategy": ntb.state_dict()},
                       MODELS / f"ext_ntb_seed{s}_ntb.pt")
            np.savez_compressed(PNL_DIR / f"ext_ntb_seed{s}_ntb.npz",
                                pnl=rep.pnl.numpy())
            state["runs"]["ntb"].append({
                "seed": s,
                "p0": rep.summary["risk"],
                "cvar_0.99": rep.summary["cvar_0.99"],
                "mean_cost": rep.summary["mean_cost"],
                "turnover": turnover(rep.holdings),
                "val_loss": hist["val_loss"],
            })
            print(f"  NTB     : p0 = {rep.summary['risk']:.4f}  "
                  f"notional turnover = {state['runs']['ntb'][-1]['turnover']}")
            write_state()

        # ----- arm (b): baseline simpler, warm-start + fine-tune -------------
        if s not in done["baseline"]:
            torch.manual_seed(s)
            base = HedgingStrategy(n_steps=N_STEPS, feature_dim=2, d=2,
                                   variant="simpler", normalisation="batch")
            cfg_w = TrainConfig(n_epochs=warm_ep, batch_size=BATCH, lr=5e-3,
                                device="cpu", seed=s, progress=False,
                                log_every=0, grad_clip=GRAD_CLIP)
            with StopWatch(f"[seed {s}] baseline warm ({warm_ep} ep)"):
                hist_w = Trainer(base, CVaR(alpha=0.5), NoCost(), cfg_w).fit(
                    ft, pt, zt, validation=validation)
            risk99 = CVaR(alpha=0.99)
            cfg_f = TrainConfig(n_epochs=fine_ep, batch_size=BATCH, lr=5e-4,
                                device="cpu", seed=s + 1000, progress=False,
                                log_every=0, grad_clip=GRAD_CLIP)
            with StopWatch(f"[seed {s}] baseline fine ({fine_ep} ep)"):
                hist_f = Trainer(base, risk99, cost, cfg_f).fit(
                    ft, pt, zt, validation=validation)
            rep = evaluator.evaluate(base, fe, pe, ze, cost, risk_measure=risk99)
            torch.save({"strategy": base.state_dict()},
                       MODELS / f"ext_ntb_seed{s}_baseline.pt")
            np.savez_compressed(PNL_DIR / f"ext_ntb_seed{s}_baseline.npz",
                                pnl=rep.pnl.numpy())
            state["runs"]["baseline"].append({
                "seed": s,
                "p0": rep.summary["risk"],
                "cvar_0.99": rep.summary["cvar_0.99"],
                "mean_cost": rep.summary["mean_cost"],
                "turnover": turnover(rep.holdings),
                # warm-phase validation is under a different objective
                # (0.5-CVaR, no cost); keep the two phases separate.
                "val_loss_warm": hist_w["val_loss"],
                "val_loss_fine": hist_f["val_loss"],
            })
            print(f"  baseline: p0 = {rep.summary['risk']:.4f}  "
                  f"notional turnover = {state['runs']['baseline'][-1]['turnover']}")
            write_state()

    state = write_state()
    print("\nSummary:")
    for arm in ("ntb", "baseline"):
        if f"{arm}_p0_mean" in state:
            print(f"  {arm:8s}: p0 = {state[f'{arm}_p0_mean']:.4f} "
                  f"± {state[f'{arm}_p0_std']:.4f}  "
                  f"(median {state[f'{arm}_p0_median']:.4f})")
    return state


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--publication", action="store_true",
                    help="N=1.5e6, 100+200/300 epochs (default: 5e5, 60+80/140)")
    args = ap.parse_args()
    run(publication=args.publication)
