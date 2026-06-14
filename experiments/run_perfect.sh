#!/usr/bin/env bash
# Final-perfection run on top of optimised streaming.
#
# Phase B  — §5.5 main (N=20M, T=30+T=240, 40 epochs)
# Phase B' — §5.5 multi-seed (5 seeds × N=5M, T=240, 40 epochs)
# Phase C  — §5.3a main (N=2M, 100+200 epochs)
# Phase C' — §5.3a multi-seed (5 seeds × N=1.5M, 100+200 epochs)
# Phase D  — §5.2 main (50+70 epochs), §5.4 multi-seed (10 seeds × N=800k × 50 epochs)
# Phase E  — build_numbers + latexmk + pytest

set -u
cd "$(dirname "$0")/.."
mkdir -p results/logs/perfect results/models

PY=python3
TIMEOUT_BIN="$(command -v gtimeout 2>/dev/null || command -v timeout 2>/dev/null || echo '')"

STATUS_FILE="results/PERFECT_STATUS.json"
$PY - <<PY
import json, datetime, os
json.dump({
  "started": datetime.datetime.now().isoformat(),
  "host": os.uname().nodename,
  "experiments": []
}, open("$STATUS_FILE","w"), indent=2)
PY

update_status() {
    $PY - "$1" "$2" "$3" "$4" <<'PY'
import json, sys, datetime, os
name, rc, dt, out = sys.argv[1:5]
s = json.load(open("results/PERFECT_STATUS.json"))
s["experiments"].append({
    "name": name, "rc": int(rc), "wall_s": float(dt), "json": out,
    "json_exists": os.path.exists(out),
    "finished_at": datetime.datetime.now().isoformat(),
})
s["last_update"] = datetime.datetime.now().isoformat()
json.dump(s, open("results/PERFECT_STATUS.json","w"), indent=2)
PY
}

run_one() {
    local name="$1" script="$2" tlimit="$3" json="$4"
    local log="results/logs/perfect/${name}.log"
    echo ""
    echo "================================================================"
    echo "[PERFECT $name] START $(date -Iseconds)  budget=${tlimit}s"
    echo "================================================================"
    local t0=$(date +%s)
    if [ -n "$TIMEOUT_BIN" ]; then
        "$TIMEOUT_BIN" --signal=SIGTERM --kill-after=120s "$tlimit" \
            $PY -u "$script" > "$log" 2>&1
    else
        $PY -u "$script" > "$log" 2>&1
    fi
    local rc=$?
    local dt=$(($(date +%s) - t0))
    echo "[PERFECT $name] END rc=$rc wall=${dt}s"
    update_status "$name" "$rc" "$dt" "$json"
}

# === Phase B: §5.5 article-scale (longest, run first while attention fresh) ===
run_one "B_5_5_main"      experiments/exp_5_5_sp500.py             10800  results/tables/exp_5_5_sp500.json
run_one "B_5_5_multiseed" experiments/exp_5_5_sp500_multiseed.py    7200  results/tables/exp_5_5_multiseed.json

# === Phase C: §5.3a article-scale ===
run_one "C_5_3a_main"      experiments/exp_5_3_transaction_costs.py             21600  results/tables/exp_5_3_transaction_costs.json
run_one "C_5_3a_multiseed" experiments/exp_5_3_transaction_costs_multiseed.py   75000  results/tables/exp_5_3a_multiseed.json

# === Phase D: close §5.2 semi-rec + §5.4 10-seed ===
run_one "D_5_2_main"        experiments/exp_5_2_heston_no_costs.py        3600  results/tables/exp_5_2.json
run_one "D_5_4_multiseed"   experiments/exp_5_4_high_dim_multiseed.py    25200  results/tables/exp_5_4_multiseed.json

# === Phase E: rebuild + compile ===
echo ""
echo "[Phase E] build_numbers + latexmk + pytest"
$PY -u report/build_numbers.py > results/logs/perfect/build_numbers.log 2>&1
echo "  build_numbers rc=$?"
(cd report && latexmk -pdf -interaction=nonstopmode main.tex) > results/logs/perfect/latexmk.log 2>&1
echo "  latexmk rc=$?"
$PY -m pytest tests/ -q > results/logs/perfect/pytest.log 2>&1
echo "  pytest rc=$?"

# Sentinel
$PY - <<'PY'
import json, datetime
json.dump({"finished": datetime.datetime.now().isoformat()},
          open("results/PERFECT_COMPLETE.json","w"), indent=2)
PY

echo ""
echo "=== PERFECT RUN COMPLETE ==="
