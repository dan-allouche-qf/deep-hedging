"""Root-cause diagnostic for Section 5.4 — is the decoupling-bound violation
a finite-training artefact?

Article eq. (36): for five i.i.d. Heston models,
    MSE_5 := E[(-Z + p0 + (delta . S)_T)^2]  <=  5 * MSE_1,
with equality at the *optimal* hedge.  Our headline run reports
ratio = MSE_5 / (5 * MSE_1) > 1, and the manuscript notes the ratio *grows*
with training because the single-asset network converges faster than the
10-instrument network.  This script tests that directly: train both for a long
horizon, recording per-epoch *test* MSE, and check whether the ratio falls
back towards <= 1 as the slower 5-asset network catches up.

Diagnostic scale (the gap is scale-insensitive per the manuscript) so it
finishes in short windows.  RESUMABLE: each of the two models is saved to the
JSON as soon as it finishes and skipped on restart (the laptop sleeps on
battery and kills the run).

Outputs:
    results/tables/rootcause_5_4_convergence.json
    results/figures/fig_5_4_convergence_parity.png
"""
from __future__ import annotations

import json

import torch
import matplotlib.pyplot as plt

from deep_hedging.networks import HedgingStrategy
from deep_hedging.risk_measures import MeanVariance
from deep_hedging.costs import NoCost
from deep_hedging.training import Trainer, TrainConfig

from _common import ensure_dirs, FIGS, TABLES, save_table, to_tensor
from exp_5_4_high_dim import simulate_multi_heston, build_tensors, K

N_TRAIN = 150_000
N_TEST = 100_000
EPOCHS = 120
BATCH = 1024
LR = 5e-3
DEVICE = "cpu"
JPATH = TABLES / "rootcause_5_4_convergence.json"


def train_record(feat_t, price_t, payoff_t, val, feature_dim, d, hidden, p0, label):
    torch.manual_seed(0)
    strat = HedgingStrategy(
        n_steps=feat_t.shape[1], feature_dim=feature_dim, d=d,
        hidden_dims=(hidden, hidden), variant="semi_recurrent",
        normalisation="batch",
    )
    cfg = TrainConfig(n_epochs=EPOCHS, batch_size=BATCH, lr=LR, device=DEVICE,
                      seed=0, p0=p0, progress=False, log_every=40)
    print(f"\n[{label}] training {EPOCHS} epochs (N={N_TRAIN:,}, hidden={hidden})", flush=True)
    hist = Trainer(strat, MeanVariance(), NoCost(), cfg).fit(
        feat_t, price_t, payoff_t, validation=val)
    return hist["val_loss"]   # E[pnl^2] on test == test MSE for MeanVariance


def _load_partial() -> dict:
    if JPATH.exists():
        try:
            return json.loads(JPATH.read_text())
        except Exception:
            return {}
    return {}


def run() -> dict:
    ensure_dirs()
    out = _load_partial()
    out.setdefault("section", "5.4 root-cause (convergence parity)")
    out.update({"n_train": N_TRAIN, "n_test": N_TEST, "epochs": EPOCHS, "batch": BATCH, "lr": LR})

    # ---- single Heston (n_H = 1) -- skip if already done -------------------
    if "mse1_per_epoch" in out:
        print("[n_H=1] resumed from JSON (skipped)", flush=True)
        mse1 = out["mse1_per_epoch"]
    else:
        sim1_tr = simulate_multi_heston(1, N_TRAIN, seed=101)
        sim1_te = simulate_multi_heston(1, N_TEST, seed=102)
        f1, p1, z1 = build_tensors(sim1_tr, 1, K)
        f1t, p1t, z1t = build_tensors(sim1_te, 1, K)
        val1 = {"features": to_tensor(f1t), "prices": to_tensor(p1t), "payoff": to_tensor(z1t)}
        mse1 = train_record(to_tensor(f1), to_tensor(p1), to_tensor(z1), val1,
                            feature_dim=2, d=2, hidden=2 + 15, p0=float(z1t.mean()), label="n_H=1")
        out["mse1_per_epoch"] = mse1
        save_table(JPATH, out)   # durable checkpoint of model 1

    # ---- five Heston (n_H = 5) -- skip if already done ---------------------
    if "mse5_per_epoch" in out:
        print("[n_H=5] resumed from JSON (skipped)", flush=True)
        mse5 = out["mse5_per_epoch"]
    else:
        sim5_tr = simulate_multi_heston(5, N_TRAIN, seed=201)
        sim5_te = simulate_multi_heston(5, N_TEST, seed=202)
        f5, p5, z5 = build_tensors(sim5_tr, 5, K)
        f5t, p5t, z5t = build_tensors(sim5_te, 5, K)
        val5 = {"features": to_tensor(f5t), "prices": to_tensor(p5t), "payoff": to_tensor(z5t)}
        mse5 = train_record(to_tensor(f5), to_tensor(p5), to_tensor(z5), val5,
                            feature_dim=10, d=10, hidden=12 * 5, p0=float(z5t.mean()), label="n_H=5")
        out["mse5_per_epoch"] = mse5
        save_table(JPATH, out)

    # ---- analysis + figure -------------------------------------------------
    ratio = [m5 / (5.0 * m1) for m1, m5 in zip(mse1, mse5)]
    epochs = list(range(1, len(ratio) + 1))
    best1, best5 = min(mse1), min(mse5)
    out.update({
        "ratio_per_epoch": ratio,
        "best_mse1": best1, "best_mse5": best5,
        "ratio_at_best_each": best5 / (5.0 * best1),
        "ratio_at_epoch50": ratio[49] if len(ratio) >= 50 else None,
        "ratio_final": ratio[-1],
    })
    save_table(JPATH, out)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(epochs, mse1, label=r"$\mathrm{MSE}_1$ (single)")
    ax1.plot(epochs, [m / 5.0 for m in mse5], label=r"$\mathrm{MSE}_5 / 5$ (5-asset)")
    ax1.set_xlabel("epoch"); ax1.set_ylabel("test MSE"); ax1.set_yscale("log")
    ax1.set_title("Convergence: single vs 5-asset hedge"); ax1.legend()
    ax2.axhline(1.0, color="k", ls="--", lw=1, label="bound = 1")
    ax2.plot(epochs, ratio, color="C3")
    ax2.set_xlabel("epoch"); ax2.set_ylabel(r"$\mathrm{MSE}_5 / (5\,\mathrm{MSE}_1)$")
    ax2.set_title("Decoupling ratio vs training"); ax2.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "fig_5_4_convergence_parity.png", dpi=150)
    plt.close(fig)

    print(f"\nratio @epoch50={out['ratio_at_epoch50']}  "
          f"@best={out['ratio_at_best_each']:.4f}  final={out['ratio_final']:.4f}", flush=True)
    return out


if __name__ == "__main__":
    run()
