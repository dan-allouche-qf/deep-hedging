#!/bin/bash
# Self-healing watchdog for the long deep-hedging runs.
#
# The laptop sleeps (lid close / battery) and the sandbox kills the training
# jobs.  Every job is RESUMABLE (the 20M run checkpoints each epoch; the two
# root-cause ablations checkpoint per unit), so this watchdog simply relaunches
# any job that has died but is NOT yet complete.  Run it as a detached daemon:
#
#     nohup bash experiments/run_overnight.sh >/dev/null 2>&1 & disown
#
# Stop it with:  pkill -f run_overnight.sh

cd "$(dirname "$0")/.."
PY=python
WLOG=results/watchdog.log
log() { echo "$(date '+%F %T') $*" >> "$WLOG"; }

# --- completion predicates (exit 0 == already finished, skip relaunch) -------
done_20m()  { $PY -c "import json,sys;d=json.load(open('results/tables/exp_5_5_sp500.json'));sys.exit(0 if d.get('T_240',{}).get('n_train_paths')==20000000 else 1)" 2>/dev/null; }
done_54()   { $PY -c "import json,sys;d=json.load(open('results/tables/rootcause_5_4_convergence.json'));sys.exit(0 if 'ratio_final' in d else 1)" 2>/dev/null; }
done_53a()  { $PY -c "import json,sys;d=json.load(open('results/tables/rootcause_5_3a_sharing.json'));sys.exit(0 if len(d.get('results',{}))>=4 else 1)" 2>/dev/null; }

log "watchdog started (pid $$)"
while true; do
  if ! done_20m && ! pgrep -f "experiments/exp_5_5_sp500.py" >/dev/null; then
    echo "=== watchdog relaunch 20M $(date) ===" >> results/exp_5_5_20M.log
    nohup caffeinate -dimsu $PY -u experiments/exp_5_5_sp500.py >> results/exp_5_5_20M.log 2>&1 </dev/null &
    log "relaunched 20M (pid $!)"
  fi
  if ! done_54 && ! pgrep -f "experiments/rootcause_5_4_convergence.py" >/dev/null; then
    nohup env OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 caffeinate -dimsu $PY -u experiments/rootcause_5_4_convergence.py > results/rootcause_5_4.log 2>&1 </dev/null &
    log "relaunched 5_4 (pid $!)"
  fi
  if ! done_53a && ! pgrep -f "experiments/rootcause_5_3a_sharing.py" >/dev/null; then
    nohup env OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 caffeinate -dimsu $PY -u experiments/rootcause_5_3a_sharing.py > results/rootcause_5_3a.log 2>&1 </dev/null &
    log "relaunched 5_3a (pid $!)"
  fi
  if done_20m && done_54 && done_53a; then
    log "all three complete — watchdog exiting"
    break
  fi
  sleep 120
done
