"""Prepare and score a source-labeled profanity holdout without tuning the detector."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path
from random import Random

from backend.rules import analyze_text
from evaluate_hindi import CONTACT_PATTERN, canonical_text, language_slice
from evaluate_profanity import CATEGORIES


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / ".evaluation-data" / "profanity-holdout"
DATASET = OUTPUT / "holdout.csv"
FIELDS = ("slice", "source", "source_id", "label", "target", "text")
SOURCE_CHECKSUMS = {
    "english.parquet": "410f803ff161e7c4ba005db7de5b444cac413f4861bf056b0fd69d670d75aa08",
    "hindi.parquet": "33343fd0ef8592e2eab7aea81f59dd434bb681b8538ce0da930efdd80cd29006",
}
SALA = "साला"
PRICK = "prick"


def read_source(source_dir: Path, filename: str, columns: list[str]) -> list[dict]:
    from pyarrow import parquet

    path = source_dir / filename
    if sha256(path.read_bytes()).hexdigest() != SOURCE_CHECKSUMS[filename]:
        raise ValueError(f"Source checksum mismatch for {filename}")
    return parquet.read_table(path, columns=columns).to_pylist()


def prepare(source_dir: Path) -> None:
    seen = set()
    for name in ("semantic_demo.csv", "multilingual_smoke.csv", "hindi_hinglish_challenge.csv", "profanity_challenge.csv"):
        with (ROOT / "backend/data" / name).open(encoding="utf-8", newline="") as handle:
            seen.update(canonical_text(row["text"]) for row in csv.DictReader(handle))

    english = read_source(source_dir, "english.parquet", ["text", "obscene"])
    hindi = read_source(source_dir, "hindi.parquet", ["toxic_sentence", "neutral_sentence"])
    english_focus = (29696, 36623, 60070, 85850)
    hindi_focus = (190, 209, 443, 596)
    rows = []

    def eligible(text: str) -> bool:
        return (
            bool(text)
            and text[0] not in "=+-@"
            and not CONTACT_PATTERN.search(text)
            and canonical_text(text) not in seen
        )

    for index in english_focus:
        rows.append(("English prick", "civil_comments", index, "profane", PRICK, english[index]["text"]))
    for index in hindi_focus:
        rows.append(("Hindi साला", "paradetox_hi", index, "profane", SALA, hindi[index]["toxic_sentence"]))
    rows.extend([
        ("English prick", "wiktionary_prick", "95605462-sensation", "ordinary", PRICK,
         "I felt a sharp prick as the nurse took a sample of blood."),
        ("Hindi साला", "sahityapedia", "281698-kinship", "ordinary", SALA,
         "उसकी इस अदा पे मेरा साला फिदा हो गया था,"),
        ("Hindi साला", "iitb_shabdamitra", "saala-year-sense", "ordinary", SALA,
         "मनोज की तीन साला लड़की मीना बहुत समझदार है।"),
        ("Hindi साला", "wiktionary_saala", "87999334-intensifier", "profane", SALA,
         "वाह, भाई, साला टॉपर है तू!"),
    ])
    for _, source, source_id, _, target, text in rows:
        if not eligible(text.strip()) or text.casefold().count(target) != 1:
            raise ValueError(f"Ineligible focus row: {source}/{source_id}")
        seen.add(canonical_text(text))

    # Exclude exact duplicates even if their source ratings disagree.
    counts = Counter(canonical_text(row["text"]) for row in english)
    english_groups = {"obscene": [], "zero obscenity": []}
    for index, row in enumerate(english):
        text = row["text"].strip()
        if not eligible(text) or counts[canonical_text(text)] > 1 or PRICK in text.casefold():
            continue
        score = row["obscene"]
        if score == 0 or score >= 0.5:
            label = "obscene" if score >= 0.5 else "zero obscenity"
            english_groups[label].append(("English comments", "civil_comments", index, label, "", text))

    rng = Random(42)
    for group in english_groups.values():
        rows.extend(rng.sample(group, 200))

    for index, row in enumerate(hindi):
        original = row["toxic_sentence"].strip()
        rewrite = row["neutral_sentence"].strip()
        if index in hindi_focus or canonical_text(original) == canonical_text(rewrite):
            continue
        if all(eligible(text) and language_slice(text) == "hindi" for text in (original, rewrite)):
            rows.append(("Hindi pairs", "paradetox_hi", index, "toxic original", "", original))
            rows.append(("Hindi pairs", "paradetox_hi", index, "neutral rewrite", "", rewrite))
            seen.update(canonical_text(text) for text in (original, rewrite))

    OUTPUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    with DATASET.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(FIELDS)
        writer.writerows(rows)
    print(f"Prepared {len(rows)} rows at {DATASET}")


def score(output_path: Path = OUTPUT / "predictions.csv") -> None:
    frozen = DATASET.read_bytes()
    print(f"Holdout SHA-256 {sha256(frozen).hexdigest()}")
    counts = Counter()
    with DATASET.open(encoding="utf-8", newline="") as source, output_path.open(
        "w", encoding="utf-8", newline="",
    ) as output:
        reader = csv.DictReader(source)
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow((*FIELDS[:-1], "flagged", "profanity_quotes"))
        for row in reader:
            hits = [
                incident.quote for incident in analyze_text(row["text"]).incidents
                if incident.category in CATEGORIES
            ]
            target = row["target"]
            flagged = any(quote.casefold() == target for quote in hits) if target else bool(hits)
            counts[row["slice"], row["label"], flagged] += 1
            writer.writerow((*[row[field] for field in FIELDS[:-1]], int(flagged), " | ".join(hits)))
    if DATASET.read_bytes() != frozen:
        raise RuntimeError("Holdout changed during scoring.")
    for subset, label in sorted({(subset, label) for subset, label, _ in counts}):
        flagged = counts[subset, label, True]
        print(f"{subset} | {label} | {flagged}/{flagged + counts[subset, label, False]} flagged")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, help="Prepare from the two pinned Parquet files.")
    args = parser.parse_args()
    if args.source_dir:
        prepare(args.source_dir)
    else:
        score()
