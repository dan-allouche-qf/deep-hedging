# Deep Hedging — an independent PyTorch reproduction

![Python](https://img.shields.io/badge/python-3.13-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.12-ee4c2c.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Tests](https://img.shields.io/badge/tests-72%20passing-brightgreen.svg)
<!-- When published, replace the static Tests badge with the live CI one:
![CI](https://github.com/<your-username>/deep-hedging/actions/workflows/ci.yml/badge.svg) -->

A from-scratch PyTorch reproduction of

> **Buehler, H., Gonon, L., Teichmann, J., & Wood, B. (2019).** Deep Hedging.
> *Quantitative Finance, 19*(8), 1271–1291. https://doi.org/10.1080/14697688.2019.1571683

The idea, in one sentence: **parametrise the trading strategy directly by a
neural network and train it to minimise a convex risk measure on the terminal
hedging error** — a hedging method that is *model-agnostic* (it only needs
simulated scenarios) and copes natively with the three frictions that break the
textbook Greeks picture: transaction costs, risk-limit constraints, and
model mis-specification.

This repository re-implements the framework end-to-end, reproduces the four
numerical experiments of Section 5, adds four original extensions, and reports
an **honest, side-by-side comparison** with the paper — including the gaps that
do *not* reproduce and a root-cause diagnosis of why.

---

## Headline result — the deep hedge beats the practitioner benchmark

On the **S&P 500** experiment (§5.5), hedging a 240-day call under a
GJR-GARCH(1,1) Student-*t* model fitted to real index data, trained at the
**article's full scale of N = 2×10⁷ paths**, the deep hedge attains a **lower
out-of-sample hedging-error MSE than the daily-recalibrated Black–Scholes hedge
used by practitioners**:

| Hedge (T = 240, N = 2×10⁷) | Realised MSE | vs BS |
|---|---|---|
| Daily-recalibrated Black–Scholes | 5.30 × 10⁻⁴ | — |
| **Deep hedge (this work)** | **3.90 × 10⁻⁴** | **0.74× (−26%)** |

The ordering carries error bars **at the paper's own scale**: across 4
independent seeds at N = 2×10⁷ (fresh training *and* test paths each) the MSE
ratio is **0.714 ± 0.016** (4/4 deep < BS; paired-bootstrap 95% CI on the
original seed: [0.715, 0.764]), and it also holds 5/5 at N = 5×10⁶. This
reproduces the paper's central economic claim at the paper's own training scale.

![S&P 500 hedging-error distribution: deep vs Black–Scholes](results/figures/fig_5_5_pnl_hist_T240.png)

> A reproduction lesson worth its own line: the deep hedge *loses* by 14× if fed
> only the spot price, because the BS benchmark gets the conditional volatility
> for free from its realised-vol filter. Feeding the GARCH conditional vol as a
> second feature removes the information asymmetry — and flips the result from
> 14.4× *worse* to 0.74× *better*.

---

## What reproduces, and what doesn't (honest scorecard)

Every "Paper" value below is anchored to what the published article
actually reports, with its provenance (body text vs the typeset table
inside Figure 5).

| § | Quantity | Paper | This work | Status |
|---|---|---|---|---|
| 5.2 | Risk-neutral price *q* (Heston) | 1.69 (text) | 1.69 | ✅ |
| 5.2 | Deep indifference price *p₀* (α=0.5) | 1.94 (text, semi-recurrent) | 1.98 ± 0.03 (simpler) | ✅ |
| 5.3a | 0.99-CVaR price, ε=1% cost, simpler | 6.74 (fig. 5 table) | 4.83–4.89 | 🟠 ours *lower* |
| 5.3a | 0.99-CVaR price, ε=1% cost, recurrent | 5.51 (fig. 5 table) | 6.52 | 🟠 +18% |
| 5.3a | architecture ordering under cost | recurrent < simpler | simpler < recurrent | ❌ diagnosed |
| 5.3b | Whalley–Wilmott cost exponent | 2/3 *imposed* (BS); 0.71 fit (Heston); **0.93 closed-form WW** on this grid | 0.89 / 0.87 | ✅ matches WW reference |
| 5.4 | Decoupling ratio MSE₅/(5·MSE₁) | 1.13 *realised* (p. 1289) | 1.35 ± 0.30 (10-seed) | ✅ consistent |
| 5.4 | Ratio at adequate capacity | ≤ 1 (bound, exact optima) | **1.07** | ✅ |
| 5.5 | T=240 deep MSE < BS MSE (N=2×10⁷) | ≈ 20% lower (text) | **29 ± 2% lower (4 seeds)** | ✅ |
| 5.5 | T=240 deep < BS across seeds | deep < BS | 4/4 at 2×10⁷; 5/5 at 5×10⁶ | ✅ |
| 5.5 | T=30 historical backtest, mean P&L (300 windows) | deep 4.3 > BS 3.2 | deep 17.4 > BS 16.7 (paired CI [+0.06, +1.39]) | ✅ |
| 5.2 | 0.99-CVaR price, no cost | 3.49 (text) | **3.49 ± 0.78** (5-seed mean) | ✅ |

Two anchoring corrections matter here (both verified against the published
PDF): the often-quoted **3.49 is the article's *frictionless* α=0.99 price**
(text p. 1285, §5.2) — not the with-cost target — and the §5.4 bound `≤ 1`
holds only for *exact* optima, the article's own realised ratio being
1.13/(5×0.20) = 1.13. Correctly anchored, the one genuine non-reproduction is
the **architecture ordering under transaction costs**:

- **§5.3a ordering** — the article reports its recurrent network beating the
  simpler one (5.51 vs 6.74); we robustly find the opposite, and our simpler
  price (4.83–4.89) is *below* both. Weight-sharing, training scale and several
  fine-tuning schedules are all ruled out as the cause
  (`rootcause_5_3a_sharing.py`, `rootcause_5_3a_v2/v3.py`); the likeliest
  explanation is our (disclosed) two-phase warm-start, which the article does
  not use.
- **§5.4** — the apparent "violation" is a finite-training effect the paper
  itself exhibits; adequate capacity (hidden 100, 300 epochs) recovers the
  bound at **1.07** (`rootcause_5_4_v2.py`).

Full discussion, deviations table and figures: [`report/main.pdf`](report/main.pdf).

---

## What this project demonstrates

- **Stochastic modelling** — exact Heston variance sampling (non-central χ²
  Poisson–Gamma mixture in the Feller-violated regime), GJR-GARCH(1,1)
  Student-*t* MLE on real data, variance-swap replication.
- **Derivative pricing** — Lewis (2001) Fourier pricing for Heston, with a
  quadrature-accuracy study; daily-recalibrated Black–Scholes benchmark.
- **Deep learning for control** — per-step, recurrent (LSTM/GRU),
  causal-attention (Transformer) and no-transaction-band hedging networks in
  PyTorch, mini-batch SGD on the OCE objective, memory-bounded streaming
  training over 2×10⁷ paths on a 16 GB laptop.
- **Risk** — CVaR / entropic / OCE and spectral (Wang-transform) distortion
  risk measures.
- **Research engineering** — 72 unit tests, fixed-seed reproducibility, a
  build pipeline where the report's generated tables and discussion are
  *emitted from JSON artefacts* by `build_numbers.py`, multi-seed error bars
  and bootstrap CIs throughout, and a compiled LaTeX report.

| Component | Where |
|---|---|
| `src/deep_hedging/markets/` | Heston, Black–Scholes, GJR-GARCH simulators; variance swap |
| `src/deep_hedging/networks/` | per-step, LSTM/GRU, causal-attention, and no-transaction-band strategies |
| `src/deep_hedging/risk_measures/` | CVaR, entropic, OCE, variance, spectral |
| `src/deep_hedging/costs/` | proportional, fixed, cross-asset costs |
| `src/deep_hedging/training/` | trainer (Adam) + evaluator |
| `src/deep_hedging/benchmarks/` | Heston model delta; practitioner BS |
| `experiments/` | one script per section + extensions + root-cause diagnostics |
| `report/` | LaTeX manuscript, auto-built from `results/` |

---

## Quickstart

```bash
pip install -e .[dev]      # install (PyTorch CPU/MPS auto-selected)
pytest                     # 72 tests
python experiments/exp_5_2_heston_no_costs.py   # ~8 min, smallest full experiment
```

Reproduce everything (see [`REPRODUCE.md`](REPRODUCE.md) for exact wall-clock
times and the article-scale recipe):

```bash
make experiments          # all sections + extensions
make report               # build_numbers.py + latexmk -> report/main.pdf
```

Heavy runs (the 2×10⁷-path S&P 500 training) stream paths from an HDF5 cache and
checkpoint every epoch, so they resume after interruption.

---

## Reproducibility

Pinned dependencies (`pyproject.toml`), fixed per-experiment seeds, and a
SHA-256 checksum on the one external dataset (S&P 500 daily closes). Reference
machine: Apple M3, 16 GB, CPU-only. See [`REPRODUCE.md`](REPRODUCE.md).

## Citation

If you use this reproduction, please cite the original article and this work
(see [`CITATION.cff`](CITATION.cff)).

## License

[MIT](LICENSE) © 2026 Dan Allouche
