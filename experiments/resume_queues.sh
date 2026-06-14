#!/bin/zsh
# Resume after pause: wait for the ALREADY-RUNNING R1 (pid $1) to exit,
# then finish the short queue (R1 remainder if any, R7), updating the
# same status file the long queue polls.
set -u
PID=${1:-0}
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
if [[ "$PID" != "0" ]]; then
  while ps -p "$PID" > /dev/null 2>&1; do sleep 60; done
fi
# R1: resumes (skips finished units) or exits immediately if complete
run_step R1_alpha099_nocost python experiments/exp_5_2_alpha099_multiseed.py
run_step R7_ext1_budget_sweep python experiments/extensions/ext_1_budget_sweep.py
echo "short queue (resumed) complete" >> results/short_queue_master.log
