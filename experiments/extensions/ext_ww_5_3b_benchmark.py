"""Whalley-Wilmott closed-form band benchmark for Section 5.3b (BS leg).

The deep-hedge convergence experiment (exp_5_3_convergence_rate.py)
fits an empirical exponent of ~0.89 against the Whalley-Wilmott
asymptotic 2/3.  That gap conflates two things: how fast the *optimal*
band strategy approaches the asymptotic rate at our (finite) epsilon
grid and discretisation, and how far the *trained network* is from the
optimal strategy.  The closed-form WW band hedge (no training at all)
separates them: its exponent on the same grid is the
discretisation-level reference, and any further deviation of the deep
hedge is attributable to training.

Optionally (--ntb) adds a d=1 NTB arm in the paper-faithful
configuration of Imaki et al. (2023): band centres = BS deltas supplied
as a feature (band_center="feature"), cold-trained per cost level.

No training in the default arm; runtime ~ 2 minutes.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from deep_hedging.benchmarks import WhalleyWilmottBandHedge
from deep_hedging.costs import ProportionalCost
from deep_hedging.markets import (
    BlackScholesParams,
    BlackScholesSimulator,
    bs_call_delta,
    bs_call_price,
)
from deep_hedging.networks import NoTransactionBandStrategy
from deep_hedging.risk_measures import EntropicRisk
from deep_hedging.training import Evaluator, TrainConfig, Trainer

from _common import FIGS, TABLES, ensure_dirs, StopWatch, to_tensor

S0, SIGMA, K, T = 100.0, 0.2, 100.0, 30.0 / 365.0
N_STEPS = 30
LAMBDA = 1.0
EPSILONS = [2.0 ** (-(i + 5)) for i in range(1, 6)]  # 2^-6 .. 2^-10
N_TEST = 200_000
N_TRAIN_NTB = 500_000
SEED = 31

JPATH = TABLES / "ext_ww_benchmark.json"


def _features_and_prices(out: dict) -> tuple:
    feats = np.log(out["S"][:, :-1])[..., None]
    prices = out["S"][..., None]
    payoff = np.maximum(out["S"][:, -1] - K, 0.0)
    return feats, prices, payoff


def _slope(epsilons: list[float], diffs: list[float]) -> tuple[float, float]:
    x = np.log(np.asarray(epsilons))
    y = np.log(np.asarray(diffs))
    slope, intercept = np.polyfit(x, y, 1)
    return float(slope), float(intercept)


def run(with_ntb: bool = False) -> dict:
    ensure_dirs()
    sim = BlackScholesSimulator(BlackScholesParams(s0=S0, sigma=SIGMA))
    with StopWatch("simulate BS test paths"):
        out_test = sim.simulate(N_TEST, N_STEPS, T, seed=SEED + 1)
    feat_te, price_te, payoff_te = _features_and_prices(out_test)
    fe, pe, ze = to_tensor(feat_te), to_tensor(price_te), to_tensor(payoff_te)
    evaluator = Evaluator(device="cpu")
    risk = EntropicRisk(LAMBDA)

    # Zero-cost reference: the WW band collapses to the exact BS delta hedge.
    ww0 = WhalleyWilmottBandHedge(K, T, SIGMA, LAMBDA, epsilon=0.0,
                                  n_steps=N_STEPS)
    rep0 = evaluator.evaluate(ww0, fe, pe, ze, ProportionalCost(epsilon=0.0),
                              risk_measure=risk)
    p0_ww = rep0.summary["risk"]
    q_bs = float(bs_call_price(S0, K, T, SIGMA))
    print(f"WW p_0 (eps=0) = {p0_ww:.4f}   q = {q_bs:.4f}")

    results: dict = {
        "section": "ext WW 5.3b benchmark (BS leg)",
        "q_bs": q_bs,
        "p0_ww_eps0": p0_ww,
        "lambda": LAMBDA,
        "n_test": N_TEST,
        "epsilons": EPSILONS,
        "ww": {"p_eps": [], "diff_vs_p0": [], "diff_vs_q": []},
    }

    for eps in EPSILONS:
        ww = WhalleyWilmottBandHedge(K, T, SIGMA, LAMBDA, epsilon=eps,
                                     n_steps=N_STEPS)
        rep = evaluator.evaluate(ww, fe, pe, ze, ProportionalCost(epsilon=eps),
                                 risk_measure=risk)
        p_eps = rep.summary["risk"]
        results["ww"]["p_eps"].append(p_eps)
        results["ww"]["diff_vs_p0"].append(p_eps - p0_ww)
        results["ww"]["diff_vs_q"].append(p_eps - q_bs)
        print(f"  eps = {eps:.6f}: p_eps = {p_eps:.4f}  "
              f"(p_eps - p0 = {p_eps - p0_ww:.5f})")

    results["ww"]["slope_vs_p0"], _ = _slope(EPSILONS, results["ww"]["diff_vs_p0"])
    results["ww"]["slope_vs_q"], _ = _slope(EPSILONS, results["ww"]["diff_vs_q"])
    print(f"WW slope (vs p0) = {results['ww']['slope_vs_p0']:.4f}   "
          f"(vs q) = {results['ww']['slope_vs_q']:.4f}   target 2/3 = 0.667")

    # ----- optional: d=1 NTB, BS-delta-centred (paper-faithful) -------------
    if with_ntb:
        with StopWatch("simulate BS train paths"):
            out_train = sim.simulate(N_TRAIN_NTB, N_STEPS, T, seed=SEED)
        feat_tr, price_tr, payoff_tr = _features_and_prices(out_train)
        t_grid = np.linspace(0.0, T, N_STEPS + 1)[:-1]
        tau = T - t_grid

        def with_delta_feature(feats, prices):
            S = prices[..., 0]
            deltas = np.stack(
                [np.asarray(bs_call_delta(S[:, k], K, tau[k], SIGMA))
                 for k in range(N_STEPS)], axis=1)
            return np.concatenate([feats, deltas[..., None]], axis=-1)

        ftr2 = to_tensor(with_delta_feature(feat_tr, price_tr))
        fte2 = to_tensor(with_delta_feature(feat_te, price_te))
        ptr = to_tensor(price_tr); ztr = to_tensor(payoff_tr)

        results["ntb"] = {"p_eps": [], "diff_vs_p0": []}
        for eps in EPSILONS:
            torch.manual_seed(SEED)
            ntb = NoTransactionBandStrategy(
                n_steps=N_STEPS, feature_dim=2, d=1, band_center="feature",
                normalisation="batch",
            )
            r = EntropicRisk(LAMBDA)
            cfg = TrainConfig(n_epochs=80, batch_size=1024, lr=5e-3,
                              device="cpu", seed=SEED, progress=False,
                              log_every=0, grad_clip=0.3)
            with StopWatch(f"  NTB train (eps = {eps:.6f})"):
                Trainer(ntb, r, ProportionalCost(epsilon=eps), cfg).fit(
                    ftr2, ptr, ztr)
            rep = evaluator.evaluate(ntb, fte2, pe, ze,
                                     ProportionalCost(epsilon=eps),
                                     risk_measure=r)
            results["ntb"]["p_eps"].append(rep.summary["risk"])
            results["ntb"]["diff_vs_p0"].append(rep.summary["risk"] - p0_ww)
            print(f"    p_eps(NTB) = {rep.summary['risk']:.4f}")
        results["ntb"]["slope_vs_p0"], _ = _slope(
            EPSILONS, results["ntb"]["diff_vs_p0"])
        print(f"NTB slope (vs p0) = {results['ntb']['slope_vs_p0']:.4f}")

    # ----- figure: WW + deep-hedge points from the existing 5.3b JSON -------
    fig, ax = plt.subplots(figsize=(6.5, 4))
    x = np.log(np.asarray(EPSILONS))
    ax.plot(x, np.log(results["ww"]["diff_vs_p0"]), "o-", color="tab:green",
            label=f"Whalley-Wilmott band (slope {results['ww']['slope_vs_p0']:.2f})")
    conv = TABLES / "exp_5_3_convergence.json"
    if conv.exists():
        d = json.loads(conv.read_text())["bs"]
        xd = np.log(np.asarray(d["epsilons_kept"]))
        yd = np.log(np.asarray(d["diff_p_eps_p0_kept"]))
        ax.plot(xd, yd, "s", color="tab:red",
                label=f"deep hedge (slope {d['slope']:.2f})")
    if with_ntb and "ntb" in results:
        ax.plot(x, np.log(results["ntb"]["diff_vs_p0"]), "d", color="tab:purple",
                label=f"NTB, delta-centred (slope {results['ntb']['slope_vs_p0']:.2f})")
    ref = results["ww"]["diff_vs_p0"][len(EPSILONS) // 2]
    ax.plot(x, (2.0 / 3.0) * (x - x[len(EPSILONS) // 2]) + np.log(ref),
            "--", color="grey", label="slope 2/3 (reference)")
    ax.set_xlabel(r"$\log \epsilon$")
    ax.set_ylabel(r"$\log(p_\epsilon - p_0)$")
    ax.set_title("Section 5.3b (BS): cost asymptotics, closed-form vs learned")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIGS / "fig_ext_ww_convergence.png", dpi=150)
    plt.close(fig)

    JPATH.write_text(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ntb", action="store_true",
                    help="also train a d=1 BS-delta-centred NTB per cost level")
    args = ap.parse_args()
    run(with_ntb=args.ntb)
