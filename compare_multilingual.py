"""Compare harm detection on a small multilingual development smoke set."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

from backend.config import HARM_THRESHOLD
from backend.multilingual import DEFAULT_PATH, MultilingualClassifier
from backend.rules import analyze_text as analyze_rules
from backend.semantic import DEFAULT_MODEL_PATH, SemanticClassifier
from backend.service import HarmAnalysisService


SMOKE_SET = Path(__file__).resolve().parent / "backend/data/multilingual_smoke.csv"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_PATH)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_MODEL_PATH)
    arguments = parser.parse_args()
    baseline = HarmAnalysisService(semantic=SemanticClassifier(arguments.baseline.expanduser()))
    candidate = HarmAnalysisService(semantic=MultilingualClassifier(arguments.model.expanduser()))
    for name, service in (("tfidf", baseline), ("multilingual", candidate)):
        readiness = service.semantic_readiness()
        if not readiness["available"]:
            parser.error(f"{name}: {readiness['detail']}")
        print(f"{name}: {readiness['model_version']} at threshold {readiness['threshold']}")

    counts = defaultdict(Counter)
    with SMOKE_SET.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            text = row["text"]
            expected = row["harmful"] == "1"
            predictions = {
                "rules": analyze_rules(text).summary.score >= HARM_THRESHOLD,
                "tfidf": baseline.analyze_text(text)["summary"]["harm_detected"],
                "multilingual": candidate.analyze_text(text)["summary"]["harm_detected"],
            }
            for name, flagged in predictions.items():
                count = counts[row["language"], name]
                count["positives"] += expected
                count["negatives"] += not expected
                count["hits"] += expected and flagged
                count["false_flags"] += not expected and flagged
                count["benign_profanity"] += row["case"] == "benign_profanity" and flagged
            if predictions["multilingual"] != expected:
                error = "missed" if expected else "false flag"
                print(f"{row['language']} | {error} | {row['case']} | {text}")

    print("\nLanguage | System | Harmful flagged | Harmless flagged | Benign profanity flagged")
    for (language, system), count in counts.items():
        print(
            f"{language} | {system} | {count['hits']}/{count['positives']} | "
            f"{count['false_flags']}/{count['negatives']} | {count['benign_profanity']}"
        )


if __name__ == "__main__":
    main()
