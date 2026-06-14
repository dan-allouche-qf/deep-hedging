"""Run all experiments and extensions in sequence.

Each experiment writes its own log file under ``results/``. Use the
``--only`` flag to pick a single experiment.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


EXP_ROOT = Path(__file__).resolve().parent
ROOT = EXP_ROOT.parent
LOG_ROOT = ROOT / "results"

ORDER: list[tuple[str, str]] = [
    ("5.2", "exp_5_2_heston_no_costs.py"),
    ("5.3a", "exp_5_3_transaction_costs.py"),
    ("5.3b", "exp_5_3_convergence_rate.py"),
    ("5.4", "exp_5_4_high_dim.py"),
    ("5.5", "exp_5_5_sp500.py"),
    ("ext1", "extensions/ext_lstm_vs_feedforward.py"),
    ("ext2", "extensions/ext_hyperparams.py"),
    ("ext3", "extensions/ext_spectral_risk.py"),
]


def run(name: str, script: str) -> int:
    script_path = EXP_ROOT / script
    log_path = LOG_ROOT / f"{Path(script).stem}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"\n[{name}] running {script}\n  log: {log_path}")
    with open(log_path, "w") as logf:
        p = subprocess.Popen(
            [sys.executable, str(script_path)],
            cwd=str(ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            universal_newlines=True,
        )
        for line in p.stdout:               # type: ignore[union-attr]
            sys.stdout.write(line)
            logf.write(line)
        p.wait()
        rc = p.returncode
    print(f"[{name}] finished with exit code {rc}")
    return rc


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", help="Run a single experiment (e.g. 5.2, 5.3a, ext1).")
    parser.add_argument(
        "--from",
        dest="from_",
        help="Resume from a given experiment.",
    )
    args = parser.parse_args()

    todo = ORDER
    if args.only:
        todo = [(n, s) for (n, s) in ORDER if n == args.only]
        if not todo:
            raise SystemExit(f"Unknown experiment '{args.only}'. Choices: {[n for n, _ in ORDER]}")
    elif args.from_:
        idx = next((i for i, (n, _) in enumerate(ORDER) if n == args.from_), None)
        if idx is None:
            raise SystemExit(f"Unknown experiment '{args.from_}'.")
        todo = ORDER[idx:]

    fails: list[str] = []
    for name, script in todo:
        rc = run(name, script)
        if rc != 0:
            fails.append(name)
    if fails:
        print(f"\nFAILURES: {', '.join(fails)}")
        raise SystemExit(1)
    print("\nAll experiments succeeded.")


if __name__ == "__main__":
    main()
