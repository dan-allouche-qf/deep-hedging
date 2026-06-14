"""Percentile-bootstrap confidence intervals from stored P&L vectors.

Reads the full P&L vectors dumped under results/tables/pnl/ by
reeval_5_5_checkpoints.py, exp_5_2_alpha099_multiseed.py,
exp_5_3_transaction_costs_multiseed.py and ext_ntb_5_3a_multiseed.py,
and computes 95% percentile-bootstrap CIs (B = 10,000) for the
manuscript's headline statistics:

* S&P500 N=2e7 single-seed runs: deep MSE, BS MSE, and -- the money
  number -- their PAIRED ratio (deep and BS share test paths, so the
  ratio is bootstrapped jointly per resample);
* Heston runs: the empirical 0.99-CVaR of the stored P&L.

Output: results/tables/bootstrap_cis.json, consumed by
report/build_numbers.py::emit_bootstrap.  Re-run whenever new P&L
files land; processes whatever exists.  Runtime ~1 min.
"""
from __future__ import annotations

import json

import numpy as np

from _common import TABLES, ensure_dirs

PNL = TABLES / "pnl"
B = 10_000
SEED = 0
OUT = TABLES / "bootstrap_cis.json"


def boot_ci(stat_fn, *arrays: np.ndarray, b: int = B,
            rng: np.random.Generator) -> tuple[float, float, float]:
    """Percentile bootstrap of ``stat_fn(*arrays)`` with shared resampling."""
    n = arrays[0].shape[0]
    point = float(stat_fn(*arrays))
    stats = np.empty(b)
    for i in range(b):
        idx = rng.integers(0, n, size=n)
        stats[i] = stat_fn(*(a[idx] for a in arrays))
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return point, float(lo), float(hi)


def mse(x: np.ndarray) -> float:
    return float((x ** 2).mean())


def ratio_mse(deep: np.ndarray, bs: np.ndarray) -> float:
    return float((deep ** 2).mean() / (bs ** 2).mean())


def cvar99(x: np.ndarray) -> float:
    k = max(1, int(0.01 * x.size))
    return float(-np.sort(x)[:k].mean())


def run() -> dict:
    ensure_dirs()
    rng = np.random.default_rng(SEED)
    out: dict = {}

    # ----- S&P500 single-seed headline runs (paired deep/bs vectors) --------
    for label, key in [("T240_N20M_seed910", "t240_headline"),
                       ("T30_N20M_seed900", "t30_headline")]:
        f = PNL / f"sp500_{label}_pnl.npz"
        if not f.exists():
            continue
        d = np.load(f)
        deep, bs = d["deep"].astype(np.float64), d["bs"].astype(np.float64)
        for name, fn, arrays, dec in [
            (f"{key}_deep_mse", mse, (deep,), 6),
            (f"{key}_bs_mse", mse, (bs,), 6),
            (f"{key}_ratio", ratio_mse, (deep, bs), 3),
        ]:
            point, lo, hi = boot_ci(fn, *arrays, rng=rng)
            out[name] = {"point": point, "ci_low": lo, "ci_high": hi,
                         "n": int(deep.size), "B": B, "decimals": dec}
        print(f"[{label}] ratio = {out[f'{key}_ratio']['point']:.3f} "
              f"[{out[f'{key}_ratio']['ci_low']:.3f}, "
              f"{out[f'{key}_ratio']['ci_high']:.3f}]")

    # ----- Heston multi-seed runs: pooled-seed CVaR99 CIs --------------------
    for pattern, key in [("exp_5_2_alpha099_simpler_seed*.npz", "a099_simpler_cvar99"),
                         ("exp_5_3a_simpler_seed*.npz", "e53a_simpler_cvar99"),
                         ("ext_ntb_seed*_ntb.npz", "ntb_cvar99"),
                         ("ext_ntb_seed*_baseline.npz", "ntb_baseline_cvar99")]:
        files = sorted(PNL.glob(pattern))
        if not files:
            continue
        # bootstrap each seed's CVaR99, then report the cross-seed mean's CI
        per_seed = []
        for f in files:
            x = np.load(f)["pnl"].astype(np.float64)
            point, lo, hi = boot_ci(cvar99, x, b=2_000, rng=rng)
            per_seed.append((point, lo, hi))
        points = np.array([p for p, _, _ in per_seed])
        out[key] = {
            "point": float(points.mean()),
            "ci_low": float(np.mean([lo for _, lo, _ in per_seed])),
            "ci_high": float(np.mean([hi for _, _, hi in per_seed])),
            "n_seeds": len(per_seed), "B": 2_000, "decimals": 3,
            "note": "mean over seeds of per-seed bootstrap CIs",
        }
        print(f"[{key}] {out[key]['point']:.3f} "
              f"[{out[key]['ci_low']:.3f}, {out[key]['ci_high']:.3f}] "
              f"({len(per_seed)} seeds)")

    OUT.write_text(json.dumps(out, indent=2))
    print(f"wrote {OUT}")
    return out


if __name__ == "__main__":
    run()
