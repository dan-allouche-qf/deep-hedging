# `experiments/` — what runs, and what is scaffolding

This directory mixes the **reproduction pipeline** (run by `make experiments`)
with **development scaffolding** kept for transparency. A reviewer should treat
them differently:

## Reproduction pipeline (the published results)

Driven by `run_all.py` / the `Makefile`. Each writes JSON to `results/tables/`
and figures to `results/figures/`:

| Script | Section |
|---|---|
| `exp_5_2_heston_no_costs.py` | 5.2 — Heston, no costs |
| `exp_5_2_alpha099_multiseed.py` | 5.2 — frictionless α=0.99 (the article's 3.49) |
| `exp_5_3_transaction_costs.py`, `exp_5_3_convergence_rate.py` | 5.3a / 5.3b |
| `exp_5_4_high_dim.py` | 5.4 — 5-Heston |
| `exp_5_5_sp500.py` | 5.5 — S&P 500, **article scale N=2×10⁷** |
| `exp_5_5_historical_windows.py` | 5.5 — the article's T=30 protocol: 300 rolling windows, real-path evaluation |
| `exp_*_multiseed.py`, `rerun_5_5_20M_multiseed.py` | multi-seed bands (incl. N=2×10⁷) |
| `reeval_5_5_checkpoints.py`, `bootstrap_cis.py` | full P&L vectors from checkpoints → 95% bootstrap CIs |
| `extensions/ext_*.py` | Extensions 1–4 (LSTM/GRU/transformer budget sweep, hyperparameters, Wang, **NTB**) |
| `extensions/ext_ww_5_3b_benchmark.py` | closed-form Whalley–Wilmott band benchmark for 5.3b |
| `streaming.py` | HDF5-streaming trainer used by 5.5 (not run directly) |
| `_common.py` | shared helpers (not run directly) |

## Root-cause diagnostics (cited in the report's discussion)

Targeted experiments that isolate *why* two quantities don't reproduce to tight
tolerance. Referenced in `report/sections/07_discussion.tex`:

| Script | Purpose |
|---|---|
| `rootcause_5_4_convergence.py`, `rootcause_5_4_v2.py` | 5.4 decoupling ratio: finite-training artefact |
| `rootcause_5_3a_sharing.py`, `rootcause_5_3a_v2.py` | 5.3a price gap: weight-sharing ruled out; schedule probes |

## Scaffolding — NOT part of the pipeline

Kept for history/transparency; safe to ignore when reproducing:

- `smoke_*.py` — quick architecture/sanity probes used during tuning.
- `bench_streaming_opt.py`, `profile_streaming.py` — profiling the 5.5 streaming loop.
- `run_*.sh`, `run_overnight.sh`, `run_extensions.sh`, `run_all_remaining.sh`,
  `run_publication.py` — convenience orchestration/daemon wrappers (resumable,
  `caffeinate`-wrapped) used to run the long jobs unattended on a laptop. The
  canonical entry point remains `make experiments`.
