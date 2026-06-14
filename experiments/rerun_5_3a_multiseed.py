"""§5.3a multi-seed re-run at tractable scale (5 seeds × 500k)."""
from __future__ import annotations

import sys
from pathlib import Path

EXP_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(EXP_ROOT))

import exp_5_3_transaction_costs_multiseed as M

# Scaled-down: ~1.5h budget
M.N_TRAIN = 500_000
M.PRETRAIN_EPOCHS = 60
M.FINETUNE_EPOCHS = 80

print("=" * 60)
print("§5.3a multi-seed re-run (scaled)")
print(f"  N={M.N_TRAIN}, PRETRAIN={M.PRETRAIN_EPOCHS}, FINETUNE={M.FINETUNE_EPOCHS}, "
      f"seeds={M.SEEDS}")
print("=" * 60)

M.run()
