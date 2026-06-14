"""Sequential driver that runs every experiment in the publication
configuration: the bumped main runs (5.3b, 5.5) plus all multi-seed
variants (5.3a, 5.4, 5.5, ext1, ext3).  Section 5.2 multi-seed and the
fixed 5.3a main run are assumed to already be on disk.

Usage:
    python experiments/run_publication.py
"""
from __future__ import annotations

import importlib
import time
from pathlib import Path


# Each tuple is (module_path, description) — module is imported and its
# `run()` function called.  Order matters: longer / dependency-heavy jobs
# first so an early failure aborts the rest before too much compute is
# wasted on a broken upstream artefact.
JOBS = [
    ("experiments.exp_5_4_high_dim_multiseed",          "5.4 multi-seed"),
    ("experiments.extensions.ext_lstm_vs_feedforward_multiseed", "Ext.1 multi-seed"),
    ("experiments.extensions.ext_spectral_risk_multiseed",       "Ext.3 multi-seed"),
    ("experiments.exp_5_3_transaction_costs_multiseed", "5.3a multi-seed"),
    ("experiments.exp_5_3_convergence_rate",            "5.3b convergence (re-run)"),
    ("experiments.exp_5_5_sp500",                        "5.5 S&P500 (re-run)"),
    ("experiments.exp_5_5_sp500_multiseed",              "5.5 multi-seed"),
]


def main() -> None:
    import sys

    # Make the project root importable as a package
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / "experiments"))

    total_t0 = time.time()
    failures: list[tuple[str, str]] = []
    for mod_name, desc in JOBS:
        print(f"\n{'=' * 60}")
        print(f"=== {desc}")
        print(f"=== module: {mod_name}")
        print(f"{'=' * 60}")
        t0 = time.time()
        try:
            # Special path for extensions/ (uses sys.path tricks at import time)
            if mod_name.startswith("experiments.extensions."):
                bare = mod_name.split(".")[-1]
                sys.path.insert(0, str(root / "experiments" / "extensions"))
                mod = importlib.import_module(bare)
            elif mod_name.startswith("experiments."):
                bare = mod_name.split(".")[-1]
                mod = importlib.import_module(bare)
            else:
                mod = importlib.import_module(mod_name)
            mod.run()
            dt = time.time() - t0
            print(f"--- {desc} done in {dt/60:.1f} min")
        except Exception as e:
            dt = time.time() - t0
            failures.append((desc, repr(e)))
            print(f"--- {desc} FAILED after {dt/60:.1f} min: {e!r}")

    total = (time.time() - total_t0) / 60.0
    print(f"\n{'=' * 60}")
    print(f"All publication jobs done in {total:.1f} min")
    if failures:
        print("FAILURES:")
        for desc, err in failures:
            print(f"  {desc}: {err}")
    else:
        print("No failures.")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
