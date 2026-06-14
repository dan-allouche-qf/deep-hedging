"""§5.5 main re-run at tractable scale.

N=20M was impractical on this CPU (1 epoch/10h observed). Reduced to
N=2M which gives 30 epochs in roughly 1.5-2h for both T=30 and T=240.
"""
from __future__ import annotations

import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_ROOT))

import exp_5_5_sp500 as M

# Scaled-down for tractability
M.N_TRAIN = 2_000_000
M.EPOCHS = 25

print("=" * 60)
print("§5.5 re-run (scaled)")
print(f"  N={M.N_TRAIN}, EPOCHS={M.EPOCHS}")
print("=" * 60)

M.run()
