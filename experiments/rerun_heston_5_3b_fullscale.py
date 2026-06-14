"""Heston leg of §5.3b at the BS-leg's full scale (leg parity).

The current exp_5_3_convergence.json carries a BS leg at N = 1.5e6
(500 warm-start + 80 fine-tune epochs) but a Heston leg at the reduced
N = 5e5 / 200 + 40 configuration (rerun_heston_5_3b.py).  This wrapper
re-runs the Heston leg at the SAME scale as the BS leg, so the two
panels of the convergence figure are comparable.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_ROOT))

import exp_5_3_convergence_rate as M
from _common import TABLES

# Full scale, matching the BS leg's module defaults.
M.N_TRAIN = 1_500_000
M.N_TEST = 200_000
M.PRETRAIN_EPOCHS = 500
M.EPOCHS = 80

print("=" * 60)
print("§5.3b Heston re-run (FULL scale, BS-leg parity)")
print(f"  N={M.N_TRAIN}, PRETRAIN={M.PRETRAIN_EPOCHS}, EPOCHS={M.EPOCHS}")
print("=" * 60)

he = M._heston_case()

out_path = TABLES / "exp_5_3_convergence.json"
existing = json.loads(out_path.read_text())
existing["heston"] = he
existing["heston"]["n_train"] = M.N_TRAIN
existing["heston"]["pretrain_epochs"] = M.PRETRAIN_EPOCHS
existing["heston"]["fine_tune_epochs"] = M.EPOCHS
existing["heston"]["note"] = (
    f"Full-scale re-run at BS-leg parity (N={M.N_TRAIN}, "
    f"PRETRAIN={M.PRETRAIN_EPOCHS}, EPOCHS={M.EPOCHS})."
)
out_path.write_text(json.dumps(existing, indent=2))

print(f"\nHeston slope = {he['slope']:.4f}  (article's fitted 0.71; "
      f"closed-form WW reference on this grid ~0.93)")
print(f"  kept {len(he['epsilons_kept'])}/{len(he['epsilons'])} points")
