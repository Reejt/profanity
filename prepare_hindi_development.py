"""Build a local Hindi development corpus and a review queue from pinned public data."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re
from urllib.request import urlopen

from backend.config import MAX_TEXT_CHARACTERS
from backend.normalization import is_word_character
from backend.rules import analyze_text
from evaluate_hindi import CONTACT_PATTERN, canonical_text, language_slice
from evaluate_profanity_research import CATEGORIES, HOLDOUT, HOLDOUT_SHA256


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / ".evaluation-data/hindi-development-corpus"
HUB = "https://huggingface.co/datasets/textdetox"
TOXICITY_REV = "01907546324b0330d2d8b7669648cc18823323e5"
SOURCES = {
    "spans-hi": (
        f"{HUB}/multilingual_toxic_spans/resolve/ce71b06f53fbb24a796c436063d7897b5ef99bc1/data/hi-00000-of-00001.parquet",
        "b95eeeb9136789a9d919d7f44837ff7ec3529ab2a6470ebe158db6f667bb0a6a",
    ),
    "toxicity-hi": (
        f"{HUB}/multilingual_toxicity_dataset/resolve/{TOXICITY_REV}/data/hi-00000-of-00001.parquet",
        "36800d826a852194a2e3813f387826f4d84200a4151582bc4374c15aedc70402",
    ),
    "toxicity-hin": (
        f"{HUB}/multilingual_toxicity_dataset/resolve/{TOXICITY_REV}/data/hin-00000-of-00001.parquet",
        "4924f95ad04bbf59749716787bc0b0a40382fa1f953b495ae7c051d5d7830f49",
    ),
    "paradetox-test-hi": (
        f"{HUB}/multilingual_paradetox_test/resolve/6b7c50a063cbc902f3260532fd1d38045b2cbb29/data/hi-00000-of-00001.parquet",
        "33343fd0ef8592e2eab7aea81f59dd434bb681b8538ce0da930efdd80cd29006",
    ),
}
PRIORITY = (
    "uncovered_source_hint",
    "neutral_source_with_profanity_flag",
    "ambient_with_source_hint",
    "conflicting_source_labels",
    "toxic_source_without_profanity_flag",
)


def digest(raw: bytes) -> str:
    return sha256(raw).hexdigest()


def read_source(folder: Path, name: str, allow_download: bool) -> list[dict]:
    from pyarrow.parquet import read_table

    path = folder / f"{name}.parquet"
    url, expected_hash = SOURCES[name]
    if path.exists():
        raw = path.read_bytes()
    elif allow_download:
        with urlopen(url, timeout=30) as response:
            raw = response.read()
    else:
        raise FileNotFoundError(f"{path} is missing. Run with --download to fetch pinned sources.")
    if digest(raw) != expected_hash:
        raise ValueError(f"Source checksum mismatch: {name}")
    if not path.exists():
        path.write_bytes(raw)
    return read_table(path).to_pylist()


def protected_key(text: str) -> str:
    # Also exclude copies that differ only in punctuation or spacing.
    return "".join(c for c in canonical_text(text) if is_word_character(c))


def protected_texts(test_rows: list[dict]) -> tuple[set[str], dict]:
    keys = {protected_key(row[field]) for row in test_rows for field in ("toxic_sentence", "neutral_sentence")}
    archived = ROOT / ".evaluation-data/profanity-research"
    inputs = [
        *sorted((ROOT / "backend/data").glob("*.csv")),
        *sorted((ROOT / "backend/data/profanity_research").glob("*.jsonl")),
    ]
    optional = [
        HOLDOUT,
        ROOT / ".evaluation-data/hindi-hinglish/trac1_sample.csv",
        *(archived / "hindi-direction-fix" / f"{name}.jsonl" for name in ("fresh", "fresh-second", "contrasts")),
        *(archived / "hindi-clear-misses" / f"{name}.jsonl" for name in ("verification", "matched")),
    ]
    inventory = {}
    for path in inputs + optional:
        if not path.exists():
            inventory[str(path.relative_to(ROOT))] = None
            continue
        raw = path.read_bytes()
        if path == HOLDOUT and digest(raw) != HOLDOUT_SHA256:
            raise ValueError("The local source holdout is different from the frozen holdout.")
        if path.suffix == ".csv":
            with path.open(encoding="utf-8", newline="") as handle:
                keys.update(protected_key(row["text"]) for row in csv.DictReader(handle) if row.get("text"))
        else:
            for line in raw.decode("utf-8").splitlines():
                text = json.loads(line).get("text")
                if text:
                    keys.add(protected_key(text))
        inventory[str(path.relative_to(ROOT))] = digest(raw)
    keys.discard("")
    return keys, inventory


def data_rows(folder: Path, allow_download: bool, protected: set[str]):
    corpus = {}
    stats = {}
    for name in ("spans-hi", "toxicity-hi", "toxicity-hin"):
        counts = stats[name] = Counter()
        for index, row in enumerate(read_source(folder, name, allow_download)):
            counts["raw"] += 1
            source_text = row["Sentence"] if name == "spans-hi" else row["text"]
            if not source_text or not source_text.strip():
                counts["empty"] += 1
                continue
            text = source_text.strip()
            if language_slice(text) != "hindi":
                counts["outside_devanagari_filter"] += 1
                continue
            if protected_key(text) in protected:
                counts["protected_overlap"] += 1
                continue
            if CONTACT_PATTERN.search(text) or len(text) > MAX_TEXT_CHARACTERS:
                counts["contact_or_too_long"] += 1
                continue
            key = canonical_text(text)
            if key in corpus:
                counts["duplicate_kept_as_reference"] += 1
            else:
                counts["new_rows"] += 1
                corpus[key] = {
                    "id": "hindi-" + digest(key.encode("utf-8"))[:20],
                    "text": text,
                    "split": "development",
                    "profanity_annotations": None,
                    "source_refs": [],
                }
            ref = {"source": name, "row": index}
            if name == "spans-hi":
                ref["negative_connotations"] = row["Negative Connotations"]
            else:
                label = row["toxic"]
                if label not in {0, 1}:
                    raise ValueError(f"Invalid label in {name} row {index}: {label!r}")
                ref["source_toxicity"] = label
            corpus[key]["source_refs"].append(ref)
    return list(corpus.values()), stats


def hint_offsets(text: str, words: set[str]) -> list[dict]:
    hints = []
    for word in sorted(words):
        for match in re.finditer(re.escape(word), text):
            start, end = match.span()
            if start and is_word_character(text[start - 1]) and is_word_character(word[0]):
                continue
            if end < len(text) and is_word_character(text[end]) and is_word_character(word[-1]):
                continue
            hints.append({"start": start, "end": end, "text": word})
    return sorted(hints, key=lambda hint: (hint["start"], hint["end"]))


def score(corpus: list[dict]) -> tuple[list[dict], dict]:
    stats = Counter(dict.fromkeys(PRIORITY, 0))
    queue = []
    for row in corpus:
        text = row["text"]
        labels = {ref["source_toxicity"] for ref in row["source_refs"] if "source_toxicity" in ref}
        phrases = {
            phrase.strip() for ref in row["source_refs"]
            for phrase in (ref.get("negative_connotations") or "").split(",") if phrase.strip()
        }
        hints = hint_offsets(text, phrases)
        hits = [
            {"start": i.start, "end": i.end, "category": i.category, "rule_id": i.signals[0].rule_id}
            for i in analyze_text(text).incidents if i.category in CATEGORIES
        ]
        stats["rows_with_profanity_flag"] += bool(hits)
        stats["source_toxic_only"] += labels == {1}
        stats["source_neutral_only"] += labels == {0}
        stats["source_label_conflict"] += labels == {0, 1}
        stats["rows_without_binary_source_label"] += not labels
        stats["rows_with_source_hints"] += bool(phrases)
        stats["rows_with_located_hints"] += bool(hints)
        stats["rows_with_unlocated_source_phrases"] += bool(phrases - {hint["text"] for hint in hints})
        uncovered = [
            h for h in hints
            if not any(h["start"] < i["end"] and i["start"] < h["end"] for i in hits)
        ]
        reasons = []
        if uncovered:
            reasons.append(PRIORITY[0])
        if labels == {0} and hits:
            reasons.append(PRIORITY[1])
        if any(i["category"] == "ambient_profanity" and any(
            h["start"] < i["end"] and i["start"] < h["end"] for h in hints
        ) for i in hits):
            reasons.append(PRIORITY[2])
        if labels == {0, 1}:
            reasons.append(PRIORITY[3])
        if labels == {1} and not hits:
            reasons.append(PRIORITY[4])
        if reasons:
            stats.update(reasons)
            queue.append({
                "id": row["id"], "text": text, "source_refs": row["source_refs"], "review_reasons": reasons,
                "source_hints": hints, "uncovered_hints": uncovered, "detector_spans": hits,
                "profanity_annotations": None,
            })
    queue.sort(key=lambda row: (PRIORITY.index(row["review_reasons"][0]), row["id"]))
    return queue, dict(stats)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Fetch missing pinned public sources.")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    source_folder = args.output / "sources"
    source_folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    test_rows = read_source(source_folder, "paradetox-test-hi", args.download)
    protected, inventory = protected_texts(test_rows)
    corpus, source_stats = data_rows(source_folder, args.download, protected)
    queue, counts = score(corpus)
    if len({row["id"] for row in corpus}) != len(corpus):
        raise ValueError("Duplicate development row ID.")
    if any(protected_key(row["text"]) in protected for row in corpus):
        raise ValueError("Development data overlaps protected text.")

    corpus_path = args.output / "development.jsonl"
    queue_path = args.output / "review-queue.jsonl"
    write_jsonl(corpus_path, corpus)
    write_jsonl(queue_path, queue)
    summary = {
        "development_rows": len(corpus),
        "review_candidates": len(queue),
        "per_source": source_stats,
        "review_and_label_counts": counts,
        "sources": {name: {"url": url, "sha256": hash_} for name, (url, hash_) in SOURCES.items()},
        "protected_paradetox_pairs": len(test_rows),
        "protected_project_files": inventory,
        "detector_sha256": {
            path: digest((ROOT / path).read_bytes())
            for path in ("backend/rules.py", "backend/normalization.py", "backend/data/lexicon.json")
        },
        "output_sha256": {path.name: digest(path.read_bytes()) for path in (corpus_path, queue_path)},
    }
    rendered = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    (args.output / "summary.json").write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
