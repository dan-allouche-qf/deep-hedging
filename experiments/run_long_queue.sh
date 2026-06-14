#!/bin/zsh
# Long post-audit queue.  Waits for the short queue (R1/R2/R7) to finish,
# then runs the heavy steps sequentially:
#   R3  5.5 T=240 N=2e7 x 3 seeds        (~15 h)
#   NTB flagship 5.3a multi-seed          (~4 h)
#   R5  5.3a independent-paths multiseed  (~14 h)
#   R8  5.5 historical 300-window backtest (~3 h)
#   R6  5.3b Heston leg full scale        (~8 h)
#   R4  5.5 T=30 N=2e7 x 3 seeds          (~4 h)
set -u
cd "$(dirname "$0")/.."
STATUS=results/LONG_QUEUE_STATUS.json
log() { python3 - "$STATUS" "$1" "$2" << 'PYEOF'
import json, sys, time
from pathlib import Path
p = Path(sys.argv[1]); d = json.loads(p.read_text()) if p.exists() else {}
d[sys.argv[2]] = {"status": sys.argv[3], "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
p.write_text(json.dumps(d, indent=2))
PYEOF
}
# ---- wait for the short queue to finish (R7 is its last step) ----
log WAIT_SHORT_QUEUE running
while true; do
  state=$(python3 -c "
import json, pathlib
p = pathlib.Path('results/SHORT_QUEUE_STATUS.json')
d = json.loads(p.read_text()) if p.exists() else {}
s = d.get('R7_ext1_budget_sweep', {}).get('status', 'missing')
print(s)")
  if [[ "$state" == "done" || "$state" == FAILED* ]]; then break; fi
  sleep 300
done
log WAIT_SHORT_QUEUE done

run_step() {
  name=$1; shift
  log "$name" running
  if "$@" >> "results/${name}.log" 2>&1; then
    log "$name" done
  else
    log "$name" "FAILED rc=$?"
  fi
}
run_step R3_5_5_T240_20M python experiments/rerun_5_5_20M_multiseed.py --t-days 240
run_step NTB_flagship python experiments/extensions/ext_ntb_5_3a_multiseed.py
run_step R5_5_3a_indep_paths python experiments/exp_5_3_transaction_costs_multiseed.py
run_step R8_historical_T30 python experiments/exp_5_5_historical_windows.py
run_step R6_5_3b_heston_full python experiments/rerun_heston_5_3b_fullscale.py
run_step R4_5_5_T30_20M python experiments/rerun_5_5_20M_multiseed.py --t-days 30
echo "long queue complete" >> results/long_queue_master.log
