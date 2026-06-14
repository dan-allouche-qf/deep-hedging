#!/bin/zsh
# Full-power scheduling: as soon as the NTB flagship exits, mark its
# status, generate its figures, and start R6 in the freed slot.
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
while pgrep -f ext_ntb_5_3a_multiseed > /dev/null; do sleep 120; done
NTB_OK=$(python3 -c "
import json
try:
    d = json.load(open('results/tables/ext_ntb_5_3a_multiseed.json'))
    print('done' if len(d['runs']['ntb']) >= 5 and len(d['runs']['baseline']) >= 5 else 'FAILED incomplete')
except Exception:
    print('FAILED no-json')")
log NTB_flagship "$NTB_OK"
if [[ "$NTB_OK" == "done" ]]; then
  python experiments/extensions/ext_ntb_band_analysis.py >> results/NTB_flagship.log 2>&1 || true
fi
nohup caffeinate -is ./experiments/step_runner.sh R6_5_3b_heston_full python experiments/rerun_heston_5_3b_fullscale.py > /dev/null 2>&1 &
echo "R6 launched in freed NTB slot" >> results/long_queue_master.log
