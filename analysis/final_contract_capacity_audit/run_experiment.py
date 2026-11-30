"""Dispatch Experiment 7 stages; later stages require earlier results and checkpoints."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
STAGES = (
    "verify", "reproduce", "lifecycle", "contract", "capacity_audit", "capacity",
    "statistics", "context", "provenance", "pairs", "matching", "oracle",
    "figures", "tests", "reports",
)


def commands(resume: bool) -> dict[str, list[str]]:
    resume_flag = ["--resume"] if resume else []
    return {
        "verify": ["audit_protected_inputs.py", "--verify"],
        "reproduce": ["reproduce_inputs.py"],
        "lifecycle": ["page_lifecycle.py"],
        "contract": ["audit_demand_floor.py", *resume_flag],
        "capacity_audit": ["capacity_sweep.py", "--stage", "audit"],
        "capacity": ["capacity_sweep.py", "--stage", "sweep", *resume_flag],
        "statistics": ["statistical_analysis.py"],
        "context": ["paired_context_analysis.py"],
        "provenance": ["metric_provenance.py"],
        "pairs": ["pair_distribution.py"],
        "matching": ["source_disjoint_matching.py"],
        "oracle": ["belady_exactness.py"],
        "figures": ["figures.py"],
        "tests": ["deterministic_tests.py"],
        "reports": ["write_reports.py"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", action="append", choices=STAGES, help="repeatable; omit to print available stages")
    parser.add_argument("--resume", action="store_true", help="reuse checksum-valid request/capacity/policy checkpoints")
    args = parser.parse_args()
    if not args.stage:
        print("Available independent stages:", " ".join(STAGES))
        return
    stage_commands = commands(args.resume)
    for stage in args.stage:
        command = [sys.executable, *stage_commands[stage]]
        print(f"START {stage}: {' '.join(command)}", flush=True)
        subprocess.run(command, cwd=HERE, check=True)
        print(f"PASS {stage}", flush=True)


if __name__ == "__main__":
    main()
