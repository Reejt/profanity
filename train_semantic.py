#!/usr/bin/env python3
"""Train the local semantic harm signal from a reviewed CSV dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from backend.semantic import DEFAULT_MODEL_PATH, DEFAULT_THRESHOLD, SemanticTrainingError, train_semantic_model


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = BASE_DIR / "backend" / "data" / "semantic_demo.csv"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train the local char n-gram TF-IDF + logistic-regression abuse signal."
    )
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="CSV with text,label columns.")
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH, help="Trusted local artifact path.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Inference threshold stored in the artifact.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Stratified evaluation fraction.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic split and model seed.")
    args = parser.parse_args()

    try:
        report = train_semantic_model(
            args.dataset,
            args.output,
            threshold=args.threshold,
            test_size=args.test_size,
            random_state=args.seed,
        )
    except SemanticTrainingError as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
