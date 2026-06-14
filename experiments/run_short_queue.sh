#!/bin/zsh
# Short post-audit queue: R2 (reeval checkpoints) -> R1 (alpha=0.99 no-cost)
# -> R7 (Ext-1 budget sweep + transformer).  Sequential on purpose (CPU-bound).
set -u
cd "$(dirname "$0")/.."
STATUS=results/SHORT_QUEUE_STATUS.json
log() { python3 - "$STATUS" "$1" "$2" << 'PYEOF'
import json, sys, time
from pathlib import Path
p = Path(sys.argv[1]); d = json.loads(p.read_text()) if p.exists() else {}
d[sys.argv[2]] = {"status": sys.argv[3], "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
p.write_text(json.dumps(d, indent=2))
PYEOF
}
run_step() {
  name=$1; shift
  log "$name" running
  if "$@" >> "results/${name}.log" 2>&1; then
    log "$name" done
  else
    log "$name" "FAILED rc=$?"
  fi
}
run_step R2_reeval_5_5 python experiments/reeval_5_5_checkpoints.py
run_step R1_alpha099_nocost python experiments/exp_5_2_alpha099_multiseed.py
run_step R7_ext1_budget_sweep python experiments/extensions/ext_1_budget_sweep.py
echo "short queue complete" >> results/short_queue_master.log
