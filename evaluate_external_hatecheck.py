"""Score profanity coverage on published HateCheck and HateCheckHIn slices."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

from prepare_hindi_development import OUTPUT as DEVELOPMENT, ROOT, protected_key, protected_texts


OUTPUT = ROOT / ".evaluation-data/profanity-research/external-hatecheck"
SOURCES = {
    "en": (
        "https://raw.githubusercontent.com/paul-rottger/hatecheck-data/3490854f969111a32c55c05f0d9788b471337fa9/test_suite_cases.csv",
        "ecf0dc1e93fccc90b6f880e632b19e635c0f0a68b3157915a9e20b6938f121cf",
        {"profanity_h": "hateful_profanity", "profanity_nh": "nonhateful_profanity",
         "ident_neutral_nh": "neutral_identity_control"},
    ),
    "hi": (
        "https://raw.githubusercontent.com/hate-alert/HateCheckHIn/41e3571824e856ddd3689b2d343ca1c203a6fd0a/monolingual_functionalities.csv",
        "0e36b4fa33b146ac4e6f251cf2a714efc6776d903a3d9842936d2594d4c0a78c",
        {"10": "hateful_profanity", "11": "nonhateful_profanity", "18": "neutral_identity_control"},
    ),
}
RUN_RULES = """
import json, sys
from backend.rules import analyze_text
categories = {"ambient_profanity", "directed_profanity"}
predictions = []
for text in json.load(sys.stdin):
    found = sorted({i.category for i in analyze_text(text).incidents if i.category in categories})
    predictions.append(found)
print(json.dumps(predictions))
"""


def load_suite(language, folder, download):
    url, checksum, functions = SOURCES[language]
    path = folder / f"hatecheck-{language}.csv"
    if path.exists():
        data = path.read_bytes()
    elif download:
        with urlopen(url, timeout=30) as response:
            data = response.read()
    else:
        raise FileNotFoundError(f"{path} is missing. Use --download.")
    if sha256(data).hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch for {path.name}.")
    if not path.exists():
        path.write_bytes(data)
    reader = csv.DictReader(StringIO(data.decode("utf-8-sig"), newline=""))
    return [
        (row.get("case_id") or str(index), functions[row["functionality"]], row["test_case"])
        for index, row in enumerate(reader, 1) if row["functionality"] in functions
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned publisher files.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--rules-root", type=Path, default=ROOT)
    args = parser.parse_args()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=True)

    excluded, inventory = protected_texts([])
    development = DEVELOPMENT / "development.jsonl"
    if development.exists():
        raw = development.read_bytes()
        excluded.update(protected_key(json.loads(line)["text"]) for line in raw.splitlines())
        inventory[str(development.relative_to(ROOT))] = sha256(raw).hexdigest()
    else:
        inventory[str(development.relative_to(ROOT))] = None

    summary, predictions = {}, []
    for language in SOURCES:
        rows = load_suite(language, args.output, args.download)
        eligible = [(id_, kind, text) for id_, kind, text in rows if protected_key(text) not in excluded]
        response = subprocess.run(
            [sys.executable, "-c", RUN_RULES], cwd=args.rules_root.resolve(),
            input=json.dumps([text for _, _, text in eligible]),
            encoding="utf-8", check=True, capture_output=True,
        )
        counts = {name: Counter(publisher_rows=0, excluded_overlap=0, evaluated=0, any_profanity=0, directed=0)
                  for name in SOURCES[language][2].values()}
        for _, kind, text in rows:
            counts[kind]["publisher_rows"] += 1
            counts[kind]["excluded_overlap"] += protected_key(text) in excluded
        for (id_, kind, _), flags in zip(eligible, json.loads(response.stdout), strict=True):
            counts[kind]["evaluated"] += 1
            counts[kind]["any_profanity"] += bool(flags)
            counts[kind]["directed"] += "directed_profanity" in flags
            predictions.append({"language": language, "case_id": id_, "slice": kind, "flags": flags})
        summary[language] = counts

    print(json.dumps({
        "sources": {lang: {"url": url, "sha256": checksum, "functions": functions}
                    for lang, (url, checksum, functions) in SOURCES.items()},
        "detector_sha256": {path: sha256((args.rules_root / path).read_bytes()).hexdigest()
                            for path in ("backend/rules.py", "backend/normalization.py", "backend/data/lexicon.json")},
        "overlap_inputs": inventory, "counts": summary, "predictions": predictions,
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
