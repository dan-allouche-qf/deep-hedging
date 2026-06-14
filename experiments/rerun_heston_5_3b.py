"""Heston-only re-run for §5.3b convergence-rate at tractable scale.

Reads the BS-leg results from the existing exp_5_3_convergence.json (filled
from the original log) and adds a fresh Heston leg with reduced
N_TRAIN / epochs so it fits in ~1h.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_ROOT))

import exp_5_3_convergence_rate as M

# Scaled-down for tractability: ~1h budget
M.N_TRAIN = 500_000
M.N_TEST = 100_000
M.PRETRAIN_EPOCHS = 200
M.EPOCHS = 40

print("=" * 60)
print("§5.3b Heston re-run (scaled)")
print(f"  N={M.N_TRAIN}, PRETRAIN={M.PRETRAIN_EPOCHS}, EPOCHS={M.EPOCHS}")
print("=" * 60)

he = M._heston_case()

# Merge with existing BS data
out_path = Path("results/tables/exp_5_3_convergence.json")
existing = json.loads(out_path.read_text())
existing["heston"] = he
existing["heston"]["n_train"] = M.N_TRAIN
existing["heston"]["pretrain_epochs"] = M.PRETRAIN_EPOCHS
existing["heston"]["fine_tune_epochs"] = M.EPOCHS
existing["heston"]["note"] = (
    f"Reduced-scale re-run (N={M.N_TRAIN}, PRETRAIN={M.PRETRAIN_EPOCHS}, "
    f"EPOCHS={M.EPOCHS}) after the article-scale run timed out before fine-tunes."
)
out_path.write_text(json.dumps(existing, indent=2))

print(f"\nHeston slope = {he['slope']:.4f}  (paper target 0.67)")
print(f"  kept {len(he['epsilons_kept'])}/{len(he['epsilons'])} points")
