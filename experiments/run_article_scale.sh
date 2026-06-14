#!/bin/bash
# Run every experiment at article-scale N, sequentially, under caffeinate
# to prevent the Mac from sleeping.
#
# Wall-clock estimate on a 16 GB Apple Silicon: ~24 hours.

set -e

cd "$(dirname "$0")/.."

# caffeinate -dims: prevent display sleep (d), idle sleep (i), manual sleep (m),
# system sleep (s). The process tree under us inherits this state.

run() {
    local name="$1"
    local script="$2"
    echo ""
    echo "============================================================"
    echo "=== Starting: $name"
    echo "=== Started at: $(date)"
    echo "============================================================"
    /usr/bin/caffeinate -dims python -u "$script" 2>&1 | tee "results/${name}.log"
    echo "============================================================"
    echo "=== Done: $name at $(date)"
    echo "============================================================"
}

# 1. Heston no-cost multi-seed (cheapest)
run exp_5_2_multiseed_full       experiments/exp_5_2_multiseed.py

# 2. Heston with proportional cost: main run
run exp_5_3a_rerun_full          experiments/exp_5_3_transaction_costs.py

# 3. Heston with cost: multi-seed
run exp_5_3a_ms_full             experiments/exp_5_3_transaction_costs_multiseed.py

# 4. High-dim 5-Heston main
run exp_5_4_full                 experiments/exp_5_4_high_dim.py

# 5. High-dim 5-Heston multi-seed
run exp_5_4_ms_full              experiments/exp_5_4_high_dim_multiseed.py

# 6. Convergence rate (BS + Heston, long warm-start)
run exp_5_3b_rerun_full          experiments/exp_5_3_convergence_rate.py

# 7. S&P500 main run at N=2*10^7 (streaming HDF5)
run exp_5_5_full                 experiments/exp_5_5_sp500.py

# 8. S&P500 multi-seed at N=5*10^6 (streaming HDF5)
run exp_5_5_ms_full              experiments/exp_5_5_sp500_multiseed.py

# 9. Build PDF
echo ""
echo "============================================================"
echo "=== Rebuilding PDF"
echo "============================================================"
python report/build_numbers.py
cd report
pdflatex -interaction=nonstopmode main.tex
bibtex main
pdflatex -interaction=nonstopmode main.tex
pdflatex -interaction=nonstopmode main.tex
echo ""
echo "All done at $(date)"
echo "PDF: report/main.pdf"
