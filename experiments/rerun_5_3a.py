"""§5.3a main re-run at tractable scale.

The article-scale run (N=4M, 100+150 epochs) timed out at 9h before
writing results. Re-run with reduced N/epochs to produce a clean JSON.
"""
from __future__ import annotations

import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_ROOT))

import exp_5_3_transaction_costs as M

# Scaled-down: ~1h budget for the headline single-run
M.N_TRAIN = 1_500_000
M.PRETRAIN_EPOCHS = 60
M.FINETUNE_EPOCHS = 80

print("=" * 60)
print("§5.3a re-run (scaled)")
print(f"  N={M.N_TRAIN}, PRETRAIN={M.PRETRAIN_EPOCHS}, FINETUNE={M.FINETUNE_EPOCHS}")
print("=" * 60)

M.run()
