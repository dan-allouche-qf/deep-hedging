"""Root-cause diagnostic for Section 5.3a — does weight-sharing close the
0.99-CVaR price gap (ours ~4.8-6.5 vs the article's 3.49)?

The library's ``HedgingStrategy`` uses *disjoint* parameters at each of the 30
trading dates.  At a tail-sensitive 0.99-CVaR objective, each per-step network
sees the worst-1% trajectories only through its own time slice; pooling the
optimisation across time (one shared network made time-aware by a
time-to-maturity feature) may hedge the tail better and thus price lower.

Trains the two-phase schedule (no-cost 0.5-CVaR warm-start -> cost 0.99-CVaR
fine-tune) for four architectures and reports p_0^theta:

    per_step_simpler      delta_k = F_k(I_k)                  (library baseline)
    per_step_semirec      delta_k = F_k(I_k, delta_{k-1})     (library baseline)
    shared_time_simpler   delta_k = F (I_k, tau_k)            (one shared net)
    shared_time_recur     delta_k = F (I_k, tau_k, delta_{k-1})

Diagnostic scale (the manuscript established the gap is *not* compute-bound).
RESUMABLE: each architecture is written to the JSON as soon as it finishes and
skipped on restart (the laptop sleeps on battery and kills the run).

Outputs: results/tables/rootcause_5_3a_sharing.json
"""
from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn as nn

from deep_hedging.costs import NoCost, ProportionalCost
from deep_hedging.markets import HestonParams
from deep_hedging.networks import HedgingStrategy
from deep_hedging.networks.feedforward import FeedForwardBlock
from deep_hedging.risk_measures import CVaR
from deep_hedging.training import Trainer, TrainConfig, Evaluator

from _common import (
    ensure_dirs, PATHS, TABLES, save_table, StopWatch, to_tensor,
    setup_call_features_and_prices, simulate_heston_with_var_swap,
)

HESTON = HestonParams(s0=100.0, v0=0.04, alpha=1.0, b=0.04, sigma=2.0, rho=-0.7)
K = 100.0
T = 30.0 / 365.0
N_STEPS = 30
N_TRAIN = 250_000
N_TEST = 150_000
EPS = 0.01
WARM_EPOCHS = 40
FINE_EPOCHS = 80
BATCH = 1024
LR_WARM = 5e-3
LR_FINE = 5e-4
GRAD_CLIP = 0.3
DEVICE = "cpu"
JPATH = TABLES / "rootcause_5_3a_sharing.json"
KINDS = ("per_step_simpler", "per_step_semirec", "shared_time_simpler", "shared_time_recur")


class SharedFFNStrategy(nn.Module):
    """One feed-forward network reused at every step, made time-aware by an
    appended time-to-maturity feature ``tau_k = (n_steps - k) / n_steps``."""

    def __init__(self, n_steps, feature_dim, d, hidden_dims=(17, 17),
                 recurrent=False, normalisation="batch"):
        super().__init__()
        self.n_steps = n_steps
        self.d = d
        self.recurrent = recurrent
        in_dim = feature_dim + 1 + (d if recurrent else 0)
        self.block = FeedForwardBlock(in_dim, d, hidden_dims, normalisation)

    def forward(self, features, batch_first=True):
        if not batch_first:
            features = features.transpose(0, 1)
        n_paths, n_steps, _ = features.shape
        out = features.new_zeros((n_paths, n_steps, self.d))
        prev = features.new_zeros((n_paths, self.d))
        for k in range(n_steps):
            tau = features.new_full((n_paths, 1), (n_steps - k) / n_steps)
            i_k = features[:, k, :]
            x = torch.cat([i_k, tau, prev], dim=-1) if self.recurrent \
                else torch.cat([i_k, tau], dim=-1)
            d_k = self.block(x)
            out[:, k, :] = d_k
            prev = d_k
        return out


def _make(kind: str) -> nn.Module:
    torch.manual_seed(0)
    if kind == "per_step_simpler":
        return HedgingStrategy(N_STEPS, feature_dim=2, d=2, variant="simpler")
    if kind == "per_step_semirec":
        return HedgingStrategy(N_STEPS, feature_dim=2, d=2, variant="semi_recurrent")
    if kind == "shared_time_simpler":
        return SharedFFNStrategy(N_STEPS, feature_dim=2, d=2, recurrent=False)
    if kind == "shared_time_recur":
        return SharedFFNStrategy(N_STEPS, feature_dim=2, d=2, recurrent=True)
    raise ValueError(kind)


def train_one(kind, args, argte, evaluator):
    strat = _make(kind)
    n_params = sum(p.numel() for p in strat.parameters())
    cfg_w = TrainConfig(n_epochs=WARM_EPOCHS, batch_size=BATCH, lr=LR_WARM,
                        device=DEVICE, seed=0, progress=False, log_every=20, grad_clip=GRAD_CLIP)
    Trainer(strat, CVaR(alpha=0.5), NoCost(), cfg_w).fit(*args)
    risk, cost = CVaR(alpha=0.99), ProportionalCost(epsilon=EPS)
    cfg_f = TrainConfig(n_epochs=FINE_EPOCHS, batch_size=BATCH, lr=LR_FINE,
                        device=DEVICE, seed=1, progress=False, log_every=20, grad_clip=GRAD_CLIP)
    Trainer(strat, risk, cost, cfg_f).fit(*args)
    rep = evaluator.evaluate(strat, *argte, cost, risk_measure=risk)
    return {"p0_cvar99": rep.summary["risk"], "cvar99": rep.summary["cvar_0.99"],
            "mean_pnl": rep.summary["mean"], "n_params": n_params}


def _load_partial() -> dict:
    if JPATH.exists():
        try:
            return json.loads(JPATH.read_text())
        except Exception:
            return {}
    return {}


def run() -> dict:
    ensure_dirs()
    print(f"Section 5.3a root-cause: weight-sharing, N={N_TRAIN:,}, eps={EPS}", flush=True)
    with StopWatch("simulate train/test"):
        tr = simulate_heston_with_var_swap(HESTON, N_TRAIN, N_STEPS, T, seed=11, cache_dir=PATHS)
        te = simulate_heston_with_var_swap(HESTON, N_TEST, N_STEPS, T, seed=12, cache_dir=PATHS)
    feat_tr, price_tr, pay_tr = setup_call_features_and_prices(tr, K, feature_kind="logS_V", include_var_swap=True)
    feat_te, price_te, pay_te = setup_call_features_and_prices(te, K, feature_kind="logS_V", include_var_swap=True)
    q = float(np.mean(pay_te))
    args = [to_tensor(x) for x in (feat_tr, price_tr, pay_tr)]
    argte = [to_tensor(x) for x in (feat_te, price_te, pay_te)]
    evaluator = Evaluator(device=DEVICE)

    out = _load_partial()
    out.update({"section": "5.3a root-cause (weight sharing)", "n_train": N_TRAIN,
                "n_test": N_TEST, "eps": EPS, "warm_epochs": WARM_EPOCHS,
                "fine_epochs": FINE_EPOCHS, "q_mc": q, "article_target_p0": 3.49})
    results = out.get("results", {})

    for kind in KINDS:
        if kind in results:
            print(f"  {kind:22s} resumed p0={results[kind]['p0_cvar99']:.4f} (skipped)", flush=True)
            continue
        with StopWatch(f"  {kind}"):
            results[kind] = train_one(kind, args, argte, evaluator)
        print(f"  {kind:22s} p0={results[kind]['p0_cvar99']:.4f} (n_params={results[kind]['n_params']})", flush=True)
        out["results"] = results
        save_table(JPATH, out)   # durable per-architecture checkpoint

    print("\nSummary (p_0^theta, target 3.49):", flush=True)
    for k in KINDS:
        print(f"  {k:22s} {results[k]['p0_cvar99']:.4f}", flush=True)
    return out


if __name__ == "__main__":
    run()
