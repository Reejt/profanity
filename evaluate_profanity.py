"""Score the profanity challenge set against the app's lexical detector."""

from collections import Counter, defaultdict
import csv
from pathlib import Path

from backend.rules import analyze_text


CHALLENGE = Path(__file__).resolve().parent / "backend/data/profanity_challenge.csv"
CATEGORIES = {"ambient_profanity", "directed_profanity"}


def main() -> None:
    totals = defaultdict(Counter)
    with CHALLENGE.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            text = row["text"]
            expected = row["expected_quote"]
            hits = [
                (incident.start, incident.end)
                for incident in analyze_text(text).incidents
                if incident.category in CATEGORIES
            ]
            expected_spans = []
            if expected:
                start = text.index(expected)
                expected_spans = [(start, start + len(expected))]
            tally = totals[row["language"]]
            tally["positives"] += bool(expected_spans)
            tally["negatives"] += not expected_spans
            tally["caught"] += bool(expected_spans and hits)
            tally["false_flags"] += bool(hits and not expected_spans)
            tally["exact_spans"] += bool(expected_spans and hits == expected_spans)
            if hits != expected_spans:
                print(f"{row['id']} ({row['case']}) expected {expected!r}, got {[text[a:b] for a, b in hits]!r}")

    for language, tally in sorted(totals.items()):
        print(
            f"{language}: {tally['caught']}/{tally['positives']} caught, "
            f"{tally['false_flags']}/{tally['negatives']} false flags, "
            f"{tally['exact_spans']}/{tally['positives']} exact positive spans"
        )


if __name__ == "__main__":
    main()
