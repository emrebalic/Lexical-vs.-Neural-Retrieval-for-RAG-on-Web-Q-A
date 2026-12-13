"""Run the six workflow steps with the tools only (no agents, no LLM).

Used to check the tools end to end and as the reference the agents' numbers must match.

    .venv\\Scripts\\python -m experiments.run_pipeline --remove-outliers
"""
from __future__ import annotations

import argparse
import json

from src.tools.evaluation import evaluate_runs
from src.tools.features import extract_features
from src.tools.filtering import filter_dataset
from src.tools.outliers import apply_outlier_decision, detect_outliers
from src.tools.retrieval import run_algorithms
from src.tools.transform import download_dataset, transform_dataset


def show(name: str, report: dict) -> None:
    keep = {k: v for k, v in report.items() if k not in ("outputs", "examples")}
    print(f"\n=== {name} ===\n{json.dumps(keep, indent=1)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--remove-outliers", action="store_true")
    ap.add_argument("--from-step", type=int, default=1, help="1..6, skip the earlier steps")
    ap.add_argument("--fraction", type=float, default=1.0)
    args = ap.parse_args()

    if args.from_step <= 1:
        download_dataset()
        show("1 transformation", transform_dataset())
    if args.from_step <= 2:
        show("2 filtering", filter_dataset())
    if args.from_step <= 3:
        show("3 feature extraction", extract_features())
    if args.from_step <= 4:
        show("4 outlier detection", detect_outliers())
        show("4 outlier decision", apply_outlier_decision(remove=args.remove_outliers))
    if args.from_step <= 5:
        show("5 algorithm execution", run_algorithms(fraction=args.fraction))
    show("6 evaluation", evaluate_runs())


if __name__ == "__main__":
    main()
