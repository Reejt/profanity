"""Score the frozen word-sense test and optionally replay the source holdout."""

import argparse
from collections import Counter
import csv
from pathlib import Path

from backend.rules import analyze_text
from evaluate_profanity import CATEGORIES
from evaluate_profanity_holdout import OUTPUT, score


ROOT = Path(__file__).resolve().parent
TEST_SET = ROOT / "backend/data/profanity_context_test.csv"


def evaluate_test_set() -> None:
    totals = Counter()
    with TEST_SET.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            text = row["text"]
            quote = row["expected_quote"]
            category = row["expected_category"]
            expected = []
            if quote:
                start = text.index(quote)
                expected.append((start, start + len(quote), category))
            actual = [
                (incident.start, incident.end, incident.category)
                for incident in analyze_text(text).incidents
                if incident.category in CATEGORIES
            ]
            reference = "profane" if quote else "ordinary"
            totals[row["language"], reference, "rows"] += 1
            totals[row["language"], reference, "correct"] += actual == expected
            if actual != expected:
                print(f"{row['id']} expected {expected}, got {actual}")
    for language, reference in sorted({(language, reference) for language, reference, _ in totals}):
        print(f"{language} | {reference} | {totals[language, reference, 'correct']}/{totals[language, reference, 'rows']} correct")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-source", action="store_true", help="Also replay the previously scored source holdout.")
    args = parser.parse_args()
    evaluate_test_set()
    if args.replay_source:
        output = OUTPUT / "context_predictions.csv"
        score(output)
        print(f"Source replay predictions: {output}")
