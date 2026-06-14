#!/bin/zsh
# step_runner.sh NAME CMD...  -- run one queue step, logging status to
# results/LONG_QUEUE_STATUS.json (same keys as run_long_queue.sh).
set -u
NAME=$1; shift
cd "$(dirname "$0")/.."
STATUS=results/LONG_QUEUE_STATUS.json
log() { python3 - "$STATUS" "$NAME" "$1" << 'PYEOF'
import json, sys, time
from pathlib import Path
p = Path(sys.argv[1]); d = json.loads(p.read_text()) if p.exists() else {}
d[sys.argv[2]] = {"status": sys.argv[3], "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
p.write_text(json.dumps(d, indent=2))
PYEOF
}
log running
if "$@" >> "results/${NAME}.log" 2>&1; then
  log done
else
  log "FAILED rc=$?"
fi
