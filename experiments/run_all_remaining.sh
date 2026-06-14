#!/bin/bash
# One sequential, resumable daemon for all remaining compute, in priority order:
#   1-2. root-cause attempt B (5.4_v2, 5.3a_v2)  <- the user's current priority
#   3-6. extensions at full scale
# Each job is skipped once its result JSON is complete; self-loops so it survives
# battery sleeps (every job also checkpoints internally).
cd "$(dirname "$0")/.."
log(){ echo "$(date '+%F %T') $*" >> results/remaining_runner.log; }
need(){ ! python -c "import json,sys;d=json.load(open('$1'));sys.exit(0 if ($2) else 1)" 2>/dev/null; }

run(){ # $1 json  $2 predicate  $3 script  $4 logfile
  if need "$1" "$2"; then log "run $3"; caffeinate -dimsu python -u "$3" >> "results/$4" 2>&1; fi
}

log "remaining runner started (pid $$)"
for pass in $(seq 1 50); do
  run results/tables/rootcause_5_4_v2.json  "'ratio_at_best' in d"                 experiments/rootcause_5_4_v2.py   rc_5_4_v2.log
  run results/tables/rootcause_5_3a_v2.json "len(d.get('results',{}))>=2"          experiments/rootcause_5_3a_v2.py  rc_5_3a_v2.log
  run results/tables/ext_1_multiseed.json   "len(d.get('runs_by_arch',{}).get('lstm',[]))>=5"  experiments/extensions/ext_lstm_vs_feedforward_multiseed.py  ext_1_ms.log
  run results/tables/ext_3_multiseed.json   "'p0_mean' in d"                       experiments/extensions/ext_spectral_risk_multiseed.py  ext_3_ms.log
  run results/tables/ext_2_hyperparams.json "'grid' in d and len(d['grid'])>=20"   experiments/extensions/ext_hyperparams.py  ext_2.log
  run results/tables/ext_3_spectral.json    "'rows' in d and len(d['rows'])>=5"    experiments/extensions/ext_spectral_risk.py  ext_3_spectral.log
  if ! need results/tables/rootcause_5_4_v2.json "'ratio_at_best' in d" \
     && ! need results/tables/rootcause_5_3a_v2.json "len(d.get('results',{}))>=2" \
     && ! need results/tables/ext_1_multiseed.json "len(d.get('runs_by_arch',{}).get('lstm',[]))>=5" \
     && ! need results/tables/ext_3_multiseed.json "'p0_mean' in d" \
     && ! need results/tables/ext_2_hyperparams.json "'grid' in d and len(d['grid'])>=20" \
     && ! need results/tables/ext_3_spectral.json "'rows' in d and len(d['rows'])>=5"; then
    log "all remaining complete — exiting"; break
  fi
  sleep 30
done
