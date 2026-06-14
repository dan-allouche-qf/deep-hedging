"""Multi-seed uncertainty envelope for the Section-5.5 headline figure.

Overlays the terminal-P&L histograms of all stored N = 2e7 T = 240
seeds (910 + the R3 seeds) as per-seed density envelopes: the deep and
BS distributions each get a min-max band across seeds, so the figure
carries run-to-run uncertainty instead of a single seed's histogram.

Output: results/figures/fig_5_5_pnl_hist_T240_ms.png
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from _common import FIGS, TABLES, ensure_dirs

PNL = TABLES / "pnl"


def run() -> None:
    ensure_dirs()
    files = sorted(PNL.glob("sp500_T240_N20M_seed*_pnl.npz"))
    if len(files) < 2:
        raise SystemExit("need at least 2 N=2e7 P&L files (run R2/R3 first)")
    deep, bs = [], []
    for f in files:
        d = np.load(f)
        deep.append(d["deep"])
        bs.append(d["bs"])
    lo = min(x.min() for x in deep + bs)
    hi = max(x.max() for x in deep + bs)
    # clip the visual range to central mass
    lo = max(lo, np.percentile(np.concatenate(deep + bs), 0.1))
    hi = min(hi, np.percentile(np.concatenate(deep + bs), 99.9))
    bins = np.linspace(lo, hi, 81)
    centers = 0.5 * (bins[1:] + bins[:-1])

    fig, ax = plt.subplots(figsize=(7, 4.2))
    for arrays, color, label in ((deep, "tab:blue", "Deep hedge"),
                                 (bs, "tab:orange", "Black-Scholes (daily)")):
        dens = np.stack([np.histogram(x, bins=bins, density=True)[0]
                         for x in arrays])
        ax.fill_between(centers, dens.min(axis=0), dens.max(axis=0),
                        alpha=0.35, color=color,
                        label=f"{label} (min-max over {len(arrays)} seeds)")
        ax.plot(centers, dens.mean(axis=0), color=color, lw=1.2)
    ax.axvline(0.0, color="grey", lw=0.5, alpha=0.5)
    ax.set_xlabel(r"terminal hedging error $-Z + q + (\delta \cdot S)_T$")
    ax.set_ylabel("density")
    ax.set_title(r"S&P500, $T_{\mathrm{days}}=240$, $N = 2 \cdot 10^7$ "
                 "— seed envelopes")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGS / "fig_5_5_pnl_hist_T240_ms.png", dpi=150)
    plt.close(fig)
    print(f"wrote fig_5_5_pnl_hist_T240_ms.png ({len(files)} seeds)")


if __name__ == "__main__":
    run()
