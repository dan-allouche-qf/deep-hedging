#!/usr/bin/env bash
# 48-hour unattended deep-hedging pipeline.
#
# Launch:
#   nohup /usr/bin/caffeinate -dims experiments/run_48h.sh \
#       > results/run_48h_master.log 2>&1 &
#   disown
#
# Per-experiment behaviour:
#   - hard wall-clock timeout via gtimeout (GNU coreutils)
#   - stdout+stderr piped to results/logs/<name>.log
#   - status appended to results/STATUS.json after each exp
#   - master script continues past any individual failure
#
# Phase 2 (report rebuild + pytest sanity) runs unconditionally at the end.

set -u
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
mkdir -p results/logs results/models

STATUS_FILE="results/STATUS.json"
PY=python3

# Locate gtimeout (GNU coreutils on macOS via brew); fall back to none + warn.
if command -v gtimeout >/dev/null 2>&1; then
    TIMEOUT_BIN="$(command -v gtimeout)"
elif command -v timeout >/dev/null 2>&1; then
    TIMEOUT_BIN="$(command -v timeout)"
else
    TIMEOUT_BIN=""
    echo "[WARN] gtimeout/timeout not found; running without per-exp wall-clock cap" >&2
fi

started_at="$(date -Iseconds)"
echo "================================================================"
echo "Deep Hedging — 48h unattended pipeline"
echo "  started:   $started_at"
echo "  cwd:       $ROOT"
echo "  python:    $($PY -V 2>&1)"
echo "  timeout:   ${TIMEOUT_BIN:-NONE}"
echo "================================================================"

# Initialise STATUS.json
$PY - <<PY
import json, datetime, os
s = {
    "started": "$started_at",
    "host": os.uname().nodename,
    "cwd": "$ROOT",
    "experiments": [],
}
with open("$STATUS_FILE", "w") as f:
    json.dump(s, f, indent=2)
PY

update_status() {
    # $1 = exp name, $2 = rc, $3 = wall-s, $4 = expected json output
    $PY - "$1" "$2" "$3" "$4" <<'PY'
import json, sys, datetime, os
name, rc, dt, out = sys.argv[1:5]
with open("results/STATUS.json", "r") as f:
    s = json.load(f)
entry = {
    "name": name,
    "rc": int(rc),
    "wall_s": float(dt),
    "json": out,
    "json_exists": os.path.exists(out),
    "finished_at": datetime.datetime.now().isoformat(),
}
s["experiments"].append(entry)
s["last_update"] = datetime.datetime.now().isoformat()
with open("results/STATUS.json", "w") as f:
    json.dump(s, f, indent=2)
PY
}

run_one() {
    # $1 = exp name, $2 = script path, $3 = timeout (sec), $4 = expected json output
    local name="$1" script="$2" tlimit="$3" json="$4"
    local log="results/logs/${name}.log"
    echo ""
    echo "----------------------------------------------------------------"
    echo "[$name] START $(date -Iseconds)  budget=${tlimit}s  log=$log"
    echo "----------------------------------------------------------------"
    local t0=$(date +%s)
    local rc=0
    if [ -n "$TIMEOUT_BIN" ]; then
        "$TIMEOUT_BIN" --signal=SIGTERM --kill-after=60s "$tlimit" \
            $PY -u "$script" > "$log" 2>&1
        rc=$?
    else
        $PY -u "$script" > "$log" 2>&1
        rc=$?
    fi
    local dt=$(($(date +%s) - t0))
    echo "[$name] END   rc=$rc  wall=${dt}s"
    update_status "$name" "$rc" "$dt" "$json"
}

# ================================================================
# Phase 1 — experiments in priority order (cheap-and-fast first)
# ================================================================

# 1. §5.2 main
run_one "01_5_2_main"        experiments/exp_5_2_heston_no_costs.py \
    3600  results/tables/exp_5_2.json

# 2. §5.2 multi-seed (5 seeds × 3M)
run_one "02_5_2_multiseed"   experiments/exp_5_2_multiseed.py \
    9000  results/tables/exp_5_2_multiseed.json

# 3. ext2 hyperparam grid (20 configs × 300k)
run_one "03_ext2_hyper"      experiments/extensions/ext_hyperparams.py \
    7200  results/tables/ext_2_hyperparams.json

# 4. ext3 spectral main (5 risks × 500k)
run_one "04_ext3_main"       experiments/extensions/ext_spectral_risk.py \
    3600  results/tables/ext_3_spectral.json

# 5. ext3 spectral multi-seed (5 seeds × 500k)
run_one "05_ext3_multiseed"  experiments/extensions/ext_spectral_risk_multiseed.py \
    7200  results/tables/ext_3_multiseed.json

# 6. ext1 LSTM main (3 archs × 500k)
run_one "06_ext1_main"       experiments/extensions/ext_lstm_vs_feedforward.py \
    5400  results/tables/ext_1_lstm.json

# 7. ext1 LSTM multi-seed (5 seeds × 3 archs × 500k)
run_one "07_ext1_multiseed"  experiments/extensions/ext_lstm_vs_feedforward_multiseed.py \
    21600  results/tables/ext_1_multiseed.json

# 8. §5.4 main (single + 5-Heston, 800k)
run_one "08_5_4_main"        experiments/exp_5_4_high_dim.py \
    10800  results/tables/exp_5_4_high_dim.json

# 9. §5.4 multi-seed (5 seeds × 600k)
run_one "09_5_4_multiseed"   experiments/exp_5_4_high_dim_multiseed.py \
    21600  results/tables/exp_5_4_multiseed.json

# 10. §5.3a main (rerun, 4M, 100+150 epochs) — high stakes
run_one "10_5_3a_main"       experiments/exp_5_3_transaction_costs.py \
    32400  results/tables/exp_5_3_transaction_costs.json

# 11. §5.3a multi-seed (5 seeds × 3M, 100+120 epochs)
run_one "11_5_3a_multiseed"  experiments/exp_5_3_transaction_costs_multiseed.py \
    54000  results/tables/exp_5_3a_multiseed.json

# 12. §5.3b convergence (fixed bug; 500 pretrain + 5 eps × 80 epochs)
run_one "12_5_3b_conv"       experiments/exp_5_3_convergence_rate.py \
    32400  results/tables/exp_5_3_convergence.json

# 13. §5.5 main (S&P500, N=20M, T=30 and T=240) — longest single run
run_one "13_5_5_main"        experiments/exp_5_5_sp500.py \
    43200  results/tables/exp_5_5_sp500.json

# 14. §5.5 multi-seed (5 seeds × N=5M, T=240)
run_one "14_5_5_multiseed"   experiments/exp_5_5_sp500_multiseed.py \
    54000  results/tables/exp_5_5_multiseed.json

# ================================================================
# Phase 2 — regenerate report numbers, figures, compile PDF
# ================================================================

echo ""
echo "================================================================"
echo "[Phase 2] regenerate LaTeX tables + compile PDF  $(date -Iseconds)"
echo "================================================================"

$PY -u report/build_numbers.py > results/logs/build_numbers.log 2>&1
rc_bn=$?
echo "[build_numbers] rc=$rc_bn"

# latexmk likes to run from the report dir; capture log
(
    cd report
    latexmk -pdf -interaction=nonstopmode main.tex
) > results/logs/latexmk.log 2>&1
rc_tex=$?
echo "[latexmk] rc=$rc_tex"

# Final sanity check
$PY -m pytest tests/ -q > results/logs/pytest_final.log 2>&1
rc_pytest=$?
echo "[pytest] rc=$rc_pytest"

# ================================================================
# Phase 3 — completion sentinel
# ================================================================

finished_at="$(date -Iseconds)"
$PY - "$finished_at" "$rc_bn" "$rc_tex" "$rc_pytest" <<'PY'
import json, sys
finished_at, rc_bn, rc_tex, rc_pytest = sys.argv[1:5]
with open("results/STATUS.json", "r") as f:
    s = json.load(f)
s["finished"] = finished_at
s["phase2"] = {
    "build_numbers_rc": int(rc_bn),
    "latexmk_rc": int(rc_tex),
    "pytest_final_rc": int(rc_pytest),
}
with open("results/STATUS.json", "w") as f:
    json.dump(s, f, indent=2)
with open("results/COMPLETE.json", "w") as f:
    json.dump({"finished": finished_at}, f, indent=2)
PY

echo ""
echo "================================================================"
echo "ALL PHASES COMPLETE at $finished_at"
echo "  STATUS.json:   results/STATUS.json"
echo "  Master log:    results/run_48h_master.log"
echo "  Report PDF:    report/main.pdf"
echo "================================================================"
