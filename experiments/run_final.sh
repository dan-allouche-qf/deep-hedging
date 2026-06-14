#!/usr/bin/env bash
# Final breakthrough runs: §5.5 main + multi-seed with sigma feature + simpler arch.
set -u
cd "$(dirname "$0")/.."
mkdir -p results/logs/final

PY=python3
TIMEOUT_BIN="$(command -v gtimeout 2>/dev/null || echo '')"

STATUS_FILE="results/FINAL_STATUS.json"
$PY - <<PY
import json, datetime
json.dump({"started": datetime.datetime.now().isoformat(), "experiments": []},
          open("$STATUS_FILE", "w"), indent=2)
PY

update_status() {
    $PY - "$1" "$2" "$3" "$4" <<'PY'
import json, sys, datetime, os
name, rc, dt, out = sys.argv[1:5]
s = json.load(open("results/FINAL_STATUS.json"))
s["experiments"].append({"name": name, "rc": int(rc), "wall_s": float(dt),
                         "json": out, "json_exists": os.path.exists(out),
                         "finished_at": datetime.datetime.now().isoformat()})
s["last_update"] = datetime.datetime.now().isoformat()
json.dump(s, open("results/FINAL_STATUS.json", "w"), indent=2)
PY
}

run_one() {
    local name="$1" script="$2" tlimit="$3" json="$4"
    local log="results/logs/final/${name}.log"
    echo ""; echo "[FINAL $name] START $(date -Iseconds) budget=${tlimit}s"
    local t0=$(date +%s)
    if [ -n "$TIMEOUT_BIN" ]; then
        "$TIMEOUT_BIN" --signal=SIGKILL "$tlimit" $PY -u "$script" > "$log" 2>&1
    else
        $PY -u "$script" > "$log" 2>&1
    fi
    local rc=$?
    local dt=$(($(date +%s) - t0))
    echo "[FINAL $name] END rc=$rc wall=${dt}s"
    update_status "$name" "$rc" "$dt" "$json"
}

# §5.5 main: full article scale N=2e7 with new arch
run_one "5_5_main"       experiments/exp_5_5_sp500.py             36000  results/tables/exp_5_5_sp500.json
# §5.5 multi-seed: 5 seeds × N=5M with new arch
run_one "5_5_multiseed"  experiments/exp_5_5_sp500_multiseed.py   28800  results/tables/exp_5_5_multiseed.json

# Rebuild
echo ""
echo "[Phase E final] rebuild"
$PY -u report/build_numbers.py > results/logs/final/build_numbers.log 2>&1
(cd report && latexmk -pdf -interaction=nonstopmode main.tex) > results/logs/final/latexmk.log 2>&1
$PY -m pytest tests/ -q > results/logs/final/pytest.log 2>&1

$PY - <<'PY'
import json, datetime
json.dump({"finished": datetime.datetime.now().isoformat()},
          open("results/FINAL_COMPLETE.json", "w"), indent=2)
PY
echo "=== FINAL COMPLETE ==="
