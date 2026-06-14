#!/usr/bin/env bash
# Post-48h targeted re-runs at tractable scale.
set -u
cd "$(dirname "$0")/.."
mkdir -p results/logs/rerun

PY=python3
TIMEOUT_BIN="$(command -v gtimeout 2>/dev/null || command -v timeout 2>/dev/null || echo '')"

run_one() {
    local name="$1" script="$2" tlimit="$3"
    local log="results/logs/rerun/${name}.log"
    echo ""
    echo "----------------------------------------------------------------"
    echo "[RERUN $name] START $(date -Iseconds)  budget=${tlimit}s"
    echo "----------------------------------------------------------------"
    local t0=$(date +%s)
    if [ -n "$TIMEOUT_BIN" ]; then
        "$TIMEOUT_BIN" --signal=SIGTERM --kill-after=60s "$tlimit" \
            $PY -u "$script" > "$log" 2>&1
    else
        $PY -u "$script" > "$log" 2>&1
    fi
    local rc=$?
    local dt=$(($(date +%s) - t0))
    echo "[RERUN $name] END rc=$rc wall=${dt}s log=$log"
}

# Order: most important first
run_one "5_3b_heston"     experiments/rerun_heston_5_3b.py    4800
run_one "5_3a_main"       experiments/rerun_5_3a.py           5400
run_one "5_3a_multiseed"  experiments/rerun_5_3a_multiseed.py 7200
run_one "5_5_main"        experiments/rerun_5_5.py            10800

# Phase 2: rebuild report
echo ""
echo "[Phase 2] build_numbers + latexmk"
$PY -u report/build_numbers.py > results/logs/rerun/build_numbers.log 2>&1
echo "  build_numbers rc=$?"
(cd report && latexmk -pdf -interaction=nonstopmode main.tex) > results/logs/rerun/latexmk.log 2>&1
echo "  latexmk rc=$?"
$PY -m pytest tests/ -q > results/logs/rerun/pytest.log 2>&1
echo "  pytest rc=$?"

# Completion sentinel
python3 -c "
import json, datetime
with open('results/RERUN_COMPLETE.json', 'w') as f:
    json.dump({'finished': datetime.datetime.now().isoformat()}, f, indent=2)
"
echo ""
echo "ALL RERUNS COMPLETE"
