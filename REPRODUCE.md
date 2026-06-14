# Reproduction Guide

This document gives the exact recipe for reproducing every numerical claim
in the manuscript *An Independent Reproduction of Deep Hedging
(Buehler et al., 2019)*.

The reference machine used to produce the publication numbers was an
Apple M-series laptop running macOS 14, using **CPU only** (no GPU/MPS).
The core single-run pipeline is ≈ 11 hours; the full publication
configuration with every multi-seed variant and post-audit experiment
(the article-scale multi-seed S&P 500 runs, the NTB flagship, the
historical-window backtest, the budget sweep) is ≈ 2–3 days of
wall-clock, comfortably parallelised across cores. The single longest
pole is one article-scale S&P 500 seed (§5.5, N = 2·10⁷, T = 240),
about **5 hours**.

## 1. Software environment

| Package | Version |
|---|---|
| Python | 3.13 |
| PyTorch | 2.12.0 |
| NumPy | 2.4.2 |
| SciPy | 1.17.1 |
| h5py | 3.16.0 |
| arch | 8.0.0 |
| yfinance | 1.3.0 |
| matplotlib | 3.10.8 |
| pandas | 3.0.3 |

Reproduce with:

```bash
git clone <repository-url>
cd deep-hedging
python -m venv .venv && source .venv/bin/activate
make install           # pip install -e .[dev]
make test              # full unit-test suite should pass
```

## 2. Data

The S&P500 daily close series is the only external dataset. It is fetched
from Yahoo Finance once and then cached locally as a parquet file. The
SHA256 of the cached file is recorded in `data/sp500/SHA256SUM`:

```
85c1bf6587253c4922ce1eb8bce4941d36aa373b59d3b674ce55775f1eff5d3b  GSPC_close.parquet
0432d6f14f5eba4bad52796f307bc1a0fe7788e93f7841e9745ce5eaed770f5a  GSPC_close_full.parquet
```

`GSPC_close.parquet` (2013–2018) drives the main §5.5 experiment;
`GSPC_close_full.parquet` (2007–2018) is the extended series used by the
historical-window backtest (`make backtest-t30`). After the first run of
Section 5.5, run `make verify-data` to confirm both files match the
publication-version hashes.

All other paths (Heston and GJR-GARCH simulations) are generated
internally from fixed seeds and are deterministic up to floating-point
non-associativity (PyTorch / BLAS).

## 3. Single-run reproduction (≈ 11 hours wall-clock, dominated by §5.5 at N=2·10⁷)

```bash
make experiments       # 5.2, 5.3a, 5.3b, 5.4, 5.5 + 3 extensions
make report            # build_numbers.py + latexmk
```

Generated artefacts:

| Path | Contents |
|---|---|
| `results/tables/*.json` | Numerical results, one JSON per experiment |
| `results/figures/*.png` | All figures appearing in the report |
| `results/paths/*.h5` | Cached simulated paths (regenerate-on-demand) |
| `report/main.pdf` | The compiled manuscript |

## 4. Publication-configuration reproduction (≈ 2–3 days wall-clock)

```bash
make all-paper         # experiments + multiseed + report
make anchors           # alpha=0.99 no-cost (the article's 3.49); WW benchmark; checkpoint re-eval
make extensions-sota   # NTB flagship + band figures + Ext-1 budget sweep (incl. transformer)
make backtest-t30      # the article's 300-window historical T=30 protocol
make bootstrap         # 95% bootstrap CIs from the stored P&L vectors
```

`multiseed` runs five seeds per main experiment; the `anchors`,
`extensions-sota`, `backtest-t30` and `bootstrap` targets add the
post-audit experiments. All long runners write a per-step status JSON
and resume from the last completed unit, so they survive interruption.

### Per-experiment wall-clock on the reference machine (CPU-only)

| Experiment | Wall-clock | Memory peak |
|---|---:|---:|
| 5.2 (Heston, no costs), 5 seeds | 20 min | 1.0 GB |
| 5.2 α=0.99 no-cost, 5 seeds (the 3.49 target) | ~4 h | 1.0 GB |
| 5.3a (Heston with costs), 5 seeds, indep. paths | ~13 h | 1.8 GB |
| 5.3b (convergence rate, BS + Heston full scale) | ~10 h | 1.5 GB |
| 5.4 (5-Heston high-dim), 10 seeds | ~1 h | 2.0 GB |
| 5.5 (S&P500, T=240), N=2·10⁷, per seed | ~5 h | 3.5 GB |
| 5.5 historical-window backtest (300 windows) | ~3 h | 1.0 GB |
| Extension 1 budget sweep (4 archs × 3 budgets × 5 seeds) | ~6 h | 1.0 GB |
| Extension 4 NTB flagship (NTB + baseline, 5 seeds) | ~5 h | 1.5 GB |
| Whalley–Wilmott closed-form benchmark | ~2 min | 1.0 GB |
| Bootstrap CIs (post-processing of stored P&L) | ~1 min | 1.0 GB |
| Report compilation | 30 s | --- |

These are sequential figures; the queue runners in `experiments/`
(`run_long_queue.sh` and the parallel `step_runner.sh`) run several of
these concurrently, cutting the wall-clock substantially on a
multi-core machine.

## 5. Sanity check after reproduction

The comparison table in `results/tables/comparison_table.tex` (also
embedded in `§7.1` of the manuscript) should match the values in the
table reported in the body of the paper to two decimal places for
`q_MC`, `p_0^θ` (simpler), and the decoupling bound; to the nearest
integer for the convergence-rate slopes; and to within one standard
deviation for the multi-seed entries.

If your reproduction deviates from these tolerances:

1. Confirm `make verify-data` passes (input dataset is byte-identical).
2. Confirm `make test` passes (numerical routines are unchanged).
3. Confirm dependency versions match those listed above (PyTorch in
   particular can shift CIR/cholesky outputs across major versions).

## 6. License and citation

Code is released under the MIT license. If you use these reproduction
results in subsequent work, please cite the original article and this
reproduction:

> Buehler, H., Gonon, L., Teichmann, J., & Wood, B. (2019).
> *Deep Hedging*. Quantitative Finance, 19(8), 1271-1291.
> https://doi.org/10.1080/14697688.2019.1571683

> Allouche, D. (2026). *An Independent Reproduction of Deep Hedging
> (Buehler et al., 2019)*. Manuscript under submission.
