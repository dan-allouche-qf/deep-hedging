#!/bin/zsh
# Wait for the current parallel wave (NTB + R5 + R8) to drain, mark NTB's
# status, then launch the final wave (R6 + R4) in parallel.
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
# NTB watcher: when its process exits, judge completeness from the JSON
while pgrep -f ext_ntb_5_3a_multiseed > /dev/null; do sleep 120; done
NTB_OK=$(python3 -c "
import json
try:
    d = json.load(open('results/tables/ext_ntb_5_3a_multiseed.json'))
    print('done' if len(d['runs']['ntb']) >= 5 and len(d['runs']['baseline']) >= 5 else 'FAILED incomplete')
except Exception:
    print('FAILED no-json')")
log NTB_flagship "$NTB_OK"
# band-analysis figures as soon as NTB is in
if [[ "$NTB_OK" == "done" ]]; then
  python experiments/extensions/ext_ntb_band_analysis.py >> results/NTB_flagship.log 2>&1 || true
fi
# wait for R5 and R8 too
while pgrep -f "exp_5_3_transaction_costs_multiseed|exp_5_5_historical_windows" > /dev/null; do sleep 120; done
# final wave, in parallel
nohup caffeinate -is ./experiments/step_runner.sh R6_5_3b_heston_full python experiments/rerun_heston_5_3b_fullscale.py > /dev/null 2>&1 &
nohup caffeinate -is ./experiments/step_runner.sh R4_5_5_T30_20M python experiments/rerun_5_5_20M_multiseed.py --t-days 30 > /dev/null 2>&1 &
echo "final wave launched" >> results/long_queue_master.log
