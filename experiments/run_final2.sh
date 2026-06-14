#!/usr/bin/env bash
# Definitive §5.5 run: arch fix (simpler+sigma+wide) + grad_clip=1.0, N=5M.
set -u
cd "$(dirname "$0")/.."
mkdir -p results/logs/final2

PY=python3
TIMEOUT_BIN="$(command -v gtimeout 2>/dev/null || echo '')"
STATUS="results/FINAL2_STATUS.json"
$PY - <<PY
import json, datetime
json.dump({"started": datetime.datetime.now().isoformat(), "experiments": []}, open("$STATUS","w"), indent=2)
PY

update() {
    $PY - "$1" "$2" "$3" "$4" <<'PY'
import json, sys, datetime, os
n,rc,dt,o=sys.argv[1:5]
s=json.load(open("results/FINAL2_STATUS.json"))
s["experiments"].append({"name":n,"rc":int(rc),"wall_s":float(dt),"json":o,"json_exists":os.path.exists(o),"finished_at":datetime.datetime.now().isoformat()})
s["last_update"]=datetime.datetime.now().isoformat()
json.dump(s,open("results/FINAL2_STATUS.json","w"),indent=2)
PY
}

run_one() {
    local name="$1" script="$2" tlimit="$3" json="$4"
    local log="results/logs/final2/${name}.log"
    echo ""; echo "[FINAL2 $name] START $(date -Iseconds) budget=${tlimit}s"
    local t0=$(date +%s)
    if [ -n "$TIMEOUT_BIN" ]; then
        "$TIMEOUT_BIN" --signal=SIGKILL "$tlimit" $PY -u "$script" > "$log" 2>&1
    else
        $PY -u "$script" > "$log" 2>&1
    fi
    local rc=$?; local dt=$(($(date +%s)-t0))
    echo "[FINAL2 $name] END rc=$rc wall=${dt}s"
    update "$name" "$rc" "$dt" "$json"
}

run_one "5_5_main"      experiments/exp_5_5_sp500.py            14400  results/tables/exp_5_5_sp500.json
run_one "5_5_multiseed" experiments/exp_5_5_sp500_multiseed.py  36000  results/tables/exp_5_5_multiseed.json

echo ""; echo "[rebuild]"
$PY -u report/build_numbers.py > results/logs/final2/build_numbers.log 2>&1
(cd report && latexmk -pdf -interaction=nonstopmode main.tex) > results/logs/final2/latexmk.log 2>&1
$PY -m pytest tests/ -q > results/logs/final2/pytest.log 2>&1
$PY - <<'PY'
import json, datetime
json.dump({"finished": datetime.datetime.now().isoformat()}, open("results/FINAL2_COMPLETE.json","w"), indent=2)
PY
echo "=== FINAL2 COMPLETE ==="
