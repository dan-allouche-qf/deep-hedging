#!/bin/bash
# Re-run the three extensions at full ("well-trained") scale, resumably.
# Self-looping: re-runs any extension whose result JSON is not yet complete,
# so it survives battery sleeps (ext_1 also checkpoints per-seed internally).
# Launch detached:  nohup bash experiments/run_extensions.sh >/dev/null 2>&1 & disown
cd "$(dirname "$0")/.."
log(){ echo "$(date '+%F %T') $*" >> results/ext_runner.log; }
need(){ ! python -c "import json,sys;d=json.load(open('$1'));sys.exit(0 if ($2) else 1)" 2>/dev/null; }

C1="len(d.get('runs_by_arch',{}).get('lstm',[]))>=5"   # ext_1 multiseed: 5 seeds
C3MS="'p0_mean' in d"                                   # ext_3 multiseed
C2="'grid' in d and len(d['grid'])>=20"                 # ext_2 hyperparam grid
C3S="'rows' in d and len(d['rows'])>=5"                 # ext_3 spectral rows

log "extensions runner started (pid $$)"
for pass in $(seq 1 40); do
  if need results/tables/ext_1_multiseed.json "$C1"; then
    log "pass $pass: ext_1_multiseed"; caffeinate -dimsu python -u experiments/extensions/ext_lstm_vs_feedforward_multiseed.py >> results/ext_1_ms.log 2>&1
  fi
  if need results/tables/ext_3_multiseed.json "$C3MS"; then
    log "pass $pass: ext_3_multiseed"; caffeinate -dimsu python -u experiments/extensions/ext_spectral_risk_multiseed.py >> results/ext_3_ms.log 2>&1
  fi
  if need results/tables/ext_2_hyperparams.json "$C2"; then
    log "pass $pass: ext_2_hyperparams"; caffeinate -dimsu python -u experiments/extensions/ext_hyperparams.py >> results/ext_2.log 2>&1
  fi
  if need results/tables/ext_3_spectral.json "$C3S"; then
    log "pass $pass: ext_3_spectral"; caffeinate -dimsu python -u experiments/extensions/ext_spectral_risk.py >> results/ext_3_spectral.log 2>&1
  fi
  if ! need results/tables/ext_1_multiseed.json "$C1" \
     && ! need results/tables/ext_3_multiseed.json "$C3MS" \
     && ! need results/tables/ext_2_hyperparams.json "$C2" \
     && ! need results/tables/ext_3_spectral.json "$C3S"; then
    log "all extensions complete — exiting"; break
  fi
  sleep 30
done
