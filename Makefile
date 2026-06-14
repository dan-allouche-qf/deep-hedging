# Convenience targets for the deep_hedging project.

PY ?= python
EXP_DIR := experiments
REPORT_DIR := report
RESULTS_DIR := results

.PHONY: help install test sim experiments multiseed report all all-paper verify-data clean clean-paths clean-results anchors extensions-sota backtest-t30 bootstrap

help:
	@echo "Targets:"
	@echo "  install        Install the package in editable mode."
	@echo "  test           Run the unit tests."
	@echo "  experiments    Run all numerical experiments (5.2 - 5.5 + extensions)."
	@echo "  multiseed      Run multi-seed variants for statistical bands."
	@echo "  anchors        Run the paper-anchor experiments (alpha=0.99 no-cost; WW benchmark)."
	@echo "  extensions-sota  NTB flagship + band analysis + Ext-1 budget sweep."
	@echo "  backtest-t30   The article's T=30 historical-window protocol (300 windows)."
	@echo "  bootstrap      Bootstrap CIs from stored P&L vectors."
	@echo "  report         Build the LaTeX report (requires latexmk)."
	@echo "  all            experiments + report"
	@echo "  all-paper      experiments + multiseed + report (publication configuration)."
	@echo "  verify-data    Check SHA256 of cached S&P500 input data."
	@echo "  clean          Remove temporary files (cached paths preserved)."
	@echo "  clean-results  Remove all generated artefacts in results/."
	@echo ""
	@echo "Variables:"
	@echo "  PY=python      Python interpreter (default: python)."

install:
	$(PY) -m pip install -e .[dev]

test:
	$(PY) -m pytest tests/

experiments:
	$(PY) $(EXP_DIR)/run_all.py

multiseed:
	$(PY) $(EXP_DIR)/exp_5_2_multiseed.py
	$(PY) $(EXP_DIR)/exp_5_3_transaction_costs_multiseed.py
	$(PY) $(EXP_DIR)/exp_5_4_high_dim_multiseed.py
	$(PY) $(EXP_DIR)/exp_5_5_sp500_multiseed.py
	$(PY) $(EXP_DIR)/extensions/ext_lstm_vs_feedforward_multiseed.py
	$(PY) $(EXP_DIR)/extensions/ext_spectral_risk_multiseed.py

anchors:
	$(PY) $(EXP_DIR)/exp_5_2_alpha099_multiseed.py
	$(PY) $(EXP_DIR)/extensions/ext_ww_5_3b_benchmark.py
	$(PY) $(EXP_DIR)/reeval_5_5_checkpoints.py

extensions-sota:
	$(PY) $(EXP_DIR)/extensions/smoke_ntb.py
	$(PY) $(EXP_DIR)/extensions/ext_ntb_5_3a_multiseed.py
	$(PY) $(EXP_DIR)/extensions/ext_ntb_band_analysis.py
	$(PY) $(EXP_DIR)/extensions/ext_1_budget_sweep.py

backtest-t30:
	$(PY) $(EXP_DIR)/exp_5_5_historical_windows.py

bootstrap:
	$(PY) $(EXP_DIR)/bootstrap_cis.py

report:
	$(PY) $(REPORT_DIR)/build_numbers.py
	cd $(REPORT_DIR) && latexmk -pdf -interaction=nonstopmode main.tex

all: experiments report

all-paper: experiments multiseed report

verify-data:
	@cd data/sp500 && shasum -a 256 -c SHA256SUM

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	rm -rf $(REPORT_DIR)/main.aux $(REPORT_DIR)/main.log $(REPORT_DIR)/main.out \
	       $(REPORT_DIR)/main.toc $(REPORT_DIR)/main.fls $(REPORT_DIR)/main.fdb_latexmk \
	       $(REPORT_DIR)/main.bbl $(REPORT_DIR)/main.blg $(REPORT_DIR)/main.synctex.gz
	rm -rf $(REPORT_DIR)/sections/*.aux

clean-paths:
	rm -rf $(RESULTS_DIR)/paths/*.h5

clean-results:
	rm -rf $(RESULTS_DIR)/figures/* $(RESULTS_DIR)/tables/* $(RESULTS_DIR)/models/*
