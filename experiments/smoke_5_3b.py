"""Smoke test for the §5.3b convergence-rate bug fix.

Runs the Black-Scholes leg of the convergence script with much smaller
N_TRAIN, PRETRAIN_EPOCHS, EPOCHS to verify the slope-filter fix works
end-to-end. The accept criterion is:
    - BS slope is finite (not NaN)
    - BS slope in [0.2, 1.5] (target ~0.67, paper)
    - At least 3 of 5 epsilon points are retained in the regression
This must pass in under 5 minutes for the smoke test to be useful.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_ROOT))

import exp_5_3_convergence_rate as M

# Override the heavy constants for a quick smoke run
M.N_TRAIN = 80_000
M.N_TEST = 40_000
M.PRETRAIN_EPOCHS = 80
M.EPOCHS = 20

print("=" * 60)
print("SMOKE TEST: §5.3b convergence-rate fix")
print(f"  N_TRAIN = {M.N_TRAIN}, PRETRAIN_EPOCHS = {M.PRETRAIN_EPOCHS}, "
      f"EPOCHS = {M.EPOCHS}, LR_PRETRAIN = {M.LR_PRETRAIN}")
print("=" * 60)

bs = M._bs_case()

print()
print("=== SMOKE RESULT (BS) ===")
print(f"  slope       = {bs['slope']}")
print(f"  intercept   = {bs['intercept']}")
print(f"  kept points = {len(bs.get('epsilons_kept', []))}/{len(bs['epsilons'])}")
print(f"  dropped     = {bs.get('dropped_points', [])}")

slope = bs["slope"]
kept = len(bs.get("epsilons_kept", []))

ok = (
    not math.isnan(slope)
    and 0.2 <= slope <= 1.5
    and kept >= 3
)

if ok:
    print("\nSMOKE TEST PASSED ✓")
    sys.exit(0)
else:
    print("\nSMOKE TEST FAILED ✗")
    print(f"  slope = {slope}  (need finite, in [0.2, 1.5])")
    print(f"  kept = {kept}/5 (need >= 3)")
    sys.exit(1)
