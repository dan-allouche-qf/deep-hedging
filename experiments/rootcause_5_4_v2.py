"""Section 5.4, attempt B — can the decoupling ratio reach <= 1 at genuine
joint convergence?

The bound MSE_5 <= 5*MSE_1 holds at the *optimal* hedge in each problem.  Our
diagnostic v1 showed the ratio falls 1.35 -> 1.19 with more epochs but plateaus
above 1.  Hypothesis: the 10-instrument problem is under-optimised at the
paper's width (12*n_H = 60).  Here we give the 5-asset network more capacity
(hidden = 100) and more epochs (300 vs 150 for the single), to test whether the
ratio reaches ~1 once the harder problem is actually converged.

RESUMABLE (per model).  Output: results/tables/rootcause_5_4_v2.json,
results/figures/fig_5_4_v2_convergence.png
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

N_TRAIN = 400_000
N_TEST = 150_000
BATCH = 1024
LR = 5e-3
DEVICE = "cpu"
EP_SINGLE = 150
EP_MULTI = 300
HID_SINGLE = 17     # paper: d + 15 = 17
HID_MULTI = 100     # paper uses 60 (=12*5); we widen to test capacity-limit
JPATH = TABLES / "rootcause_5_4_v2.json"


def train(feat, price, pay, val, fdim, d, hidden, epochs, p0, label):
    torch.manual_seed(0)
    strat = HedgingStrategy(n_steps=feat.shape[1], feature_dim=fdim, d=d,
                            hidden_dims=(hidden, hidden), variant="semi_recurrent",
                            normalisation="batch")
    cfg = TrainConfig(n_epochs=epochs, batch_size=BATCH, lr=LR, device=DEVICE,
                      seed=0, p0=p0, progress=False, log_every=50)
    print(f"[{label}] {epochs} epochs, hidden={hidden}", flush=True)
    return Trainer(strat, MeanVariance(), NoCost(), cfg).fit(feat, price, pay, validation=val)["val_loss"]


def _load():
    if JPATH.exists():
        try:
            return json.loads(JPATH.read_text())
        except Exception:
            return {}
    return {}


def run():
    ensure_dirs()
    out = _load()
    out.update({"n_train": N_TRAIN, "ep_single": EP_SINGLE, "ep_multi": EP_MULTI,
                "hidden_single": HID_SINGLE, "hidden_multi": HID_MULTI})

    if "mse1" not in out:
        tr = simulate_multi_heston(1, N_TRAIN, seed=101); te = simulate_multi_heston(1, N_TEST, seed=102)
        f, p, z = build_tensors(tr, 1, K); ft, pt, zt = build_tensors(te, 1, K)
        val = {"features": to_tensor(ft), "prices": to_tensor(pt), "payoff": to_tensor(zt)}
        out["mse1"] = train(to_tensor(f), to_tensor(p), to_tensor(z), val, 2, 2, HID_SINGLE, EP_SINGLE, float(zt.mean()), "n_H=1")
        save_table(JPATH, out)

    if "mse5" not in out:
        tr = simulate_multi_heston(5, N_TRAIN, seed=201); te = simulate_multi_heston(5, N_TEST, seed=202)
        f, p, z = build_tensors(tr, 5, K); ft, pt, zt = build_tensors(te, 5, K)
        val = {"features": to_tensor(ft), "prices": to_tensor(pt), "payoff": to_tensor(zt)}
        out["mse5"] = train(to_tensor(f), to_tensor(p), to_tensor(z), val, 10, 10, HID_MULTI, EP_MULTI, float(zt.mean()), "n_H=5")
        save_table(JPATH, out)

    mse1, mse5 = out["mse1"], out["mse5"]
    best1, best5 = min(mse1), min(mse5)
    out["best_mse1"] = best1
    out["best_mse5"] = best5
    out["ratio_at_best"] = best5 / (5.0 * best1)
    out["ratio_final"] = mse5[-1] / (5.0 * mse1[-1])
    save_table(JPATH, out)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.plot([m / 5 for m in mse5], label=r"$\mathrm{MSE}_5/5$ (hidden=100, 300ep)")
    ax.plot(mse1, label=r"$\mathrm{MSE}_1$ (hidden=17, 150ep)")
    ax.axhline(best1, color="grey", ls=":", lw=0.8)
    ax.set_yscale("log"); ax.set_xlabel("epoch"); ax.set_ylabel("test MSE")
    ax.set_title(f"5.4 attempt B — ratio at best = {out['ratio_at_best']:.3f}")
    ax.legend(); fig.tight_layout()
    fig.savefig(FIGS / "fig_5_4_v2_convergence.png", dpi=150); plt.close(fig)

    print(f"\nratio_at_best = {out['ratio_at_best']:.4f}  (target <= 1)", flush=True)
    print(f"ratio_final   = {out['ratio_final']:.4f}", flush=True)
    return out


if __name__ == "__main__":
    run()
