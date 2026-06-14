"""Regression tests for the report-number generator.

These tests exist because of a real incident: the generated discussion
body once asserted hard-coded conclusions ("the recurrent architectures
materially outperform", "the bound is satisfied") that contradicted the
JSON values they accompanied.  Every generated *verdict* must agree in
direction with its underlying data.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TBL_IN = ROOT / "results" / "tables"
SECTIONS = ROOT / "report" / "sections"
TBL_OUT = ROOT / "report" / "tables"


def _load_build_numbers():
    spec = importlib.util.spec_from_file_location(
        "build_numbers", ROOT / "report" / "build_numbers.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules["build_numbers"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def bn():
    mod = _load_build_numbers()
    mod.main()  # regenerate all include files (idempotent)
    return mod


def _read(name: str) -> str:
    return (SECTIONS / name).read_text()


def test_no_hardcoded_verdicts_in_generator(bn):
    """The phrase at the heart of the original bug must be gone; the
    "is satisfied" verdict is covered behaviourally by
    test_5_4_bound_verdict_matches_data."""
    src = (ROOT / "report" / "build_numbers.py").read_text()
    assert "materially outperform" not in src


def test_ext1_verdict_matches_data(bn):
    ms_path = TBL_IN / "ext_1_multiseed.json"
    if not ms_path.exists():
        pytest.skip("ext_1_multiseed.json not produced yet")
    ms = json.loads(ms_path.read_text())
    winner, means = bn.ext1_ranking(ms)
    body = _read("_discussion_body.tex")
    if winner == "semi-recurrent":
        assert "attains the \\emph{lowest} price" in body
        assert "outperforming the article's per-step" not in body
    else:
        assert "outperforming the article's per-step" in body


def test_5_4_bound_verdict_matches_data(bn):
    ms_path = TBL_IN / "exp_5_4_multiseed.json"
    if not ms_path.exists():
        pytest.skip("exp_5_4_multiseed.json not produced yet")
    ms = json.loads(ms_path.read_text())
    body = _read("_discussion_body.tex")
    if ms["ratio_5x_mean"] > 1.0:
        assert "is satisfied" not in body
        assert "exceeds $1$" in body
        # The honest comparator is the paper's own realised ratio.
        assert str(bn.PAPER["ratio_54_realized"]) in body
    else:
        assert "is satisfied" in body


def test_5_4_seed_label_matches_data(bn):
    ms_path = TBL_IN / "exp_5_4_multiseed.json"
    if not ms_path.exists():
        pytest.skip("exp_5_4_multiseed.json not produced yet")
    ms = json.loads(ms_path.read_text())
    body = _read("_discussion_body.tex")
    assert f"({len(ms['seeds'])}-seed" in body


def test_comparison_table_anchors_5_3a_to_figure5(bn):
    """3.49 is the article's NO-COST alpha=0.99 price (text p.1285); the
    with-cost rows must be anchored to the Figure-5 table values."""
    if not (TBL_IN / "exp_5_3_transaction_costs.json").exists():
        pytest.skip("exp_5_3_transaction_costs.json not produced yet")
    table = (TBL_OUT / "comparison_table.tex").read_text()
    assert "fig.~5 table" in table
    for line in table.splitlines():
        if "\\eps=0.01" in line:
            assert "3.49" not in line, (
                "a with-cost row is anchored to the no-cost 3.49 target: " + line
            )


def test_comparison_table_5_4_anchored_to_realized(bn):
    if not (TBL_IN / "exp_5_4_multiseed.json").exists():
        pytest.skip("exp_5_4_multiseed.json not produced yet")
    table = (TBL_OUT / "comparison_table.tex").read_text()
    assert "realised, p.~1289" in table


def test_main_writes_all_expected_files(bn):
    for name in bn.EXPECTED_TEX_FILES:
        assert (TBL_OUT / f"{name}.tex").exists(), name


# Includes that the manuscript uses INSIDE math mode must be emitted as
# bare math content -- a '$' inside them produces the classic
# "Missing $ inserted" breakage the moment a pending placeholder is
# replaced by a real value.
MATH_MODE_INCLUDES = [
    "ext_1_p0_semirec", "ext_1_p0_lstm", "ext_1_p0_gru", "ext_1_n_train",
    "exp_5_2_p0_099_nocost_simpler", "exp_5_2_p0_099_nocost_semirec",
    "ext_ntb_p0", "ext_ntb_baseline_p0", "ext_ntb_n_train",
    "ext_1_small_n", "ext_1_small_p0_semirec", "ext_1_small_p0_lstm",
    "ext_1_small_p0_gru", "ext_1_small_p0_transformer",
    "ext_1_large_p0_transformer",
]


def test_math_mode_includes_have_no_dollar(bn):
    for name in MATH_MODE_INCLUDES:
        f = TBL_OUT / f"{name}.tex"
        if not f.exists():
            continue
        content = f.read_text()
        if "pending" in content:
            continue
        assert "$" not in content, (
            f"{name}.tex contains '$' but is used inside math mode: {content!r}"
        )
