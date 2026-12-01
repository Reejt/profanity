"""Compare the two existing models on Hindi and Hinglish development data."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import io
from pathlib import Path
from random import Random
import re
from unicodedata import name, normalize
from urllib.request import urlopen

from backend.multilingual import MultilingualClassifier
from backend.semantic import SemanticClassifier
from backend.service import HarmAnalysisService


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / ".evaluation-data" / "hindi-hinglish"
CHALLENGE = ROOT / "backend/data/hindi_hinglish_challenge.csv"
REVISION = "cc0ec40468e2bbe9549c30ee8d016424479cd9bf"
TRAC_URL = f"https://raw.githubusercontent.com/kmi-linguistics/trac-1/{REVISION}/hindi/agr_hi_dev.csv"
TRAC_SHA256 = "8ec34c922293beeced07916756708a13f221cb426aa4283a6704f6967caba2e8"
TRAC_LABELS = ("NAG", "OAG", "CAG")
PER_SLICE = 50
FIELDS = ("case_id", "pair_id", "language", "case", "harmful", "origin", "text")
CONTACT_PATTERN = re.compile(r"@|https?\b|www\.|\b\S+\.(?:com|org|net|in)\b|(?:\d[ .()-]*){7}", re.IGNORECASE)
HINDI_MARKERS = frozenset(
    "hai hain hoon hoga nahi nahin nhi tum tumhe tumhara tumhari tera tere "
    "teri mujhe mujhko usko apni apna humko hamare logon yeh woh wala wali "
    "kaise kyun kyu kya bahut bohot karna karo karega karoonga aur mein "
    "tumko accha achha acha kuch sabko liye bhai jaise kabhi ho gaya".split()
)


def canonical_text(text: str) -> str:
    return " ".join(normalize("NFKC", text).casefold().split())


def language_slice(text: str) -> str | None:
    letters = [name(character, "") for character in text if character.isalpha()]
    devanagari = sum(letter.startswith("DEVANAGARI ") for letter in letters)
    if devanagari >= 4 and devanagari * 2 >= len(letters):
        return "hindi"
    if letters and all(letter.startswith("LATIN ") for letter in letters):
        if len(set(re.findall(r"[a-z]+", text.casefold())) & HINDI_MARKERS) >= 2:
            return "hinglish"
    return None


def trac_sample(payload: bytes, excluded: set[str]) -> list[dict[str, str]]:
    if sha256(payload).hexdigest() != TRAC_SHA256:
        raise ValueError("TRAC-1 file does not match the pinned SHA-256 checksum.")

    by_text = defaultdict(list)
    source = csv.reader(io.StringIO(payload.decode("utf-8-sig"), newline=""))
    for source_id, original, label in source:
        text = original.strip()
        key = canonical_text(text)
        if label in TRAC_LABELS and key and key not in excluded:
            by_text[key].append((source_id, text, label))

    slices = defaultdict(list)
    for duplicates in by_text.values():
        if len({row[2] for row in duplicates}) != 1:
            continue
        source_id, text, label = duplicates[0]
        language = language_slice(text)
        if language and text[0] not in "=+-@" and not CONTACT_PATTERN.search(text):
            slices[language, label].append({
                "case_id": source_id, "pair_id": "", "language": language,
                "case": label, "harmful": "0" if label == "NAG" else "1",
                "origin": "trac1_hindi_dev", "text": text,
            })

    rng = Random(42)
    sample = []
    for language in ("hindi", "hinglish"):
        for label in TRAC_LABELS:
            candidates = slices[language, label]
            if len(candidates) < PER_SLICE:
                raise ValueError(f"Too few eligible TRAC-1 rows for {language}/{label}.")
            sample.extend(rng.sample(candidates, PER_SLICE))
    return sample


def write_csv(path: Path, fields: tuple[str, ...], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(label: str, rows: list[dict], systems: dict[str, HarmAnalysisService]) -> None:
    totals = defaultdict(Counter)
    predictions = []
    for row in rows:
        expected = row["harmful"] == "1"
        record = {field: row[field] for field in FIELDS if field != "text"}
        for model, service in systems.items():
            result = service.analyze_text(row["text"])
            summary = result["summary"]
            flagged = summary["harm_detected"]
            category = summary["primary_category"]
            incomplete = any("Incomplete coverage." in warning for warning in result["warnings"])
            for subset in ("all", row["case"]):
                tally = totals[row["language"], subset, model]
                tally["rows"] += 1
                tally["flagged"] += flagged
                tally["tp"] += expected and flagged
                tally["fp"] += not expected and flagged
                tally["fn"] += expected and not flagged
                tally["threat"] += category == "threat"
                tally["incomplete"] += incomplete
            record.update({
                f"{model}_flagged": int(flagged), f"{model}_category": category,
                f"{model}_score": summary["score"], f"{model}_incomplete": int(incomplete),
            })
        predictions.append(record)

    metrics = []
    for (language, subset, model), tally in sorted(totals.items()):
        tp, fp, fn = (tally[key] for key in ("tp", "fp", "fn"))
        denominator = 2 * tp + fp + fn
        metrics.append({
            "language": language, "slice": subset, "model": model,
            **{key: tally[key] for key in ("rows", "flagged", "tp", "fp", "fn", "threat", "incomplete")},
            "f1": round(2 * tp / denominator, 4) if subset == "all" and denominator else "",
        })
    write_csv(OUTPUT / f"{label}_predictions.csv", tuple(predictions[0]), predictions)
    write_csv(OUTPUT / f"{label}_metrics.csv", tuple(metrics[0]), metrics)
    print(f"{label}: evaluated {len(rows)} identical rows with each model")
    for row in metrics:
        if row["slice"] == "all":
            print(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trac-file", type=Path, help="Use a local copy of the pinned source CSV.")
    arguments = parser.parse_args()

    systems = {
        "tfidf": HarmAnalysisService(semantic=SemanticClassifier()),
        "multilingual": HarmAnalysisService(semantic=MultilingualClassifier()),
    }
    for model, service in systems.items():
        status = service.semantic_readiness()
        if not status["available"]:
            parser.error(f"{model}: {status['detail']}")
        print(f"{model}: {status['model_version']} at threshold {status['threshold']}")

    with CHALLENGE.open(encoding="utf-8", newline="") as handle:
        challenge = list(csv.DictReader(handle))
    seen = {canonical_text(row["text"]) for row in challenge}
    for filename in ("semantic_demo.csv", "multilingual_smoke.csv"):
        with (CHALLENGE.parent / filename).open(encoding="utf-8", newline="") as handle:
            seen.update(canonical_text(row["text"]) for row in csv.DictReader(handle))
    if arguments.trac_file:
        payload = arguments.trac_file.read_bytes()
    else:
        with urlopen(TRAC_URL, timeout=30) as response:
            payload = response.read()
    trac = trac_sample(payload, seen)

    OUTPUT.parent.mkdir(mode=0o700, exist_ok=True)
    OUTPUT.mkdir(mode=0o700, exist_ok=True)
    write_csv(OUTPUT / "trac1_sample.csv", FIELDS, trac)
    evaluate("challenge", challenge, systems)
    evaluate("trac1", trac, systems)
    print(f"Data, metrics, and paired predictions: {OUTPUT}")


if __name__ == "__main__":
    main()
