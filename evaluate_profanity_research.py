"""Score text flags and exact Unicode spans on the English/Hindi profanity research sets."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "backend/data/profanity_research"
HOLDOUT = ROOT / ".evaluation-data/profanity-holdout/holdout.csv"
HOLDOUT_SHA256 = "5e27c0fc783010313c71e033eb5d6799472c05b74455d81b88b1bc9408f5f324"
CATEGORIES = {"ambient_profanity", "directed_profanity"}
SOURCE_DATASETS = {"source", "source-verification"}
DATASETS = ("development", "challenge", "source", "verification", "source-verification")


def load_cases(raw: bytes, dataset: str, holdout: Path) -> list[dict]:
    from backend.normalization import is_word_character

    cases = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    if dataset in SOURCE_DATASETS:
        source_csv = holdout.read_bytes()
        if sha256(source_csv).hexdigest() != HOLDOUT_SHA256:
            raise ValueError("The source holdout differs from the frozen CSV used for annotation.")
        with StringIO(source_csv.decode("utf-8"), newline="") as handle:
            source = {
                (row["source"], row["source_id"], row["label"]): row["text"]
                for row in csv.DictReader(handle)
            }
        for case in cases:
            key = (case["source"], str(case["source_id"]), case["source_label"])
            case["text"] = source[key]
    seen = set()
    for case in cases:
        if case["id"] in seen or case["language"] not in {"en", "hi"}:
            raise ValueError(f"Duplicate ID or unsupported language: {case['id']}")
        seen.add(case["id"])
        text = case["text"]
        cursor = 0
        for span in case["spans"]:
            start, end = span["start"], span["end"]
            if not (cursor <= start < end <= len(text) and span["category"] in CATEGORIES):
                raise ValueError(f"Invalid gold span: {case['id']}")
            starts_inside_word = start and is_word_character(text[start - 1]) and is_word_character(text[start])
            ends_inside_word = end < len(text) and is_word_character(text[end - 1]) and is_word_character(text[end])
            if starts_inside_word or ends_inside_word:
                raise ValueError(f"Gold span cuts through a word: {case['id']}")
            cursor = end
    return cases


def obscenity_scorer(model_path):
    """Use the pinned checkpoint's obscenity head for a sentence baseline."""
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer
    from backend.multilingual import MAX_TOKENS, MODEL_VERSION, verify_files

    verify_files(model_path)
    tokenizer = Tokenizer.from_file(str(model_path / "tokenizer.json"))
    tokenizer.no_truncation()
    config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
    index = config["label2id"]["obscene"]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(model_path / "onnx/model_quantized.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    def flag(text):
        encoded = tokenizer.encode(text)
        if len(encoded.ids) > MAX_TOKENS:
            return None
        logits = session.run(["logits"], {
            "input_ids": np.array([encoded.ids], dtype=np.int64),
            "attention_mask": np.array([encoded.attention_mask], dtype=np.int64),
        })[0][0]
        if not np.isfinite(logits[index]):
            raise ValueError("Non-finite obscenity score.")
        return bool(logits[index] >= 0)  # sigmoid(logit) >= 0.5

    return MODEL_VERSION, flag


def count_flag(counts, expected, predicted):
    if predicted is None:
        counts["abstained"] += 1
    elif predicted:
        counts["tp" if expected else "fp"] += 1
    else:
        counts["fn" if expected else "tn"] += 1


def count_spans(counts, expected, predicted):
    counts["tp"] += len(expected & predicted)
    counts["fp"] += len(predicted - expected)
    counts["fn"] += len(expected - predicted)


def evaluate(cases, analyze_text, model=None):
    groups = defaultdict(lambda: defaultdict(Counter))
    errors = []
    for case in cases:
        expected = {(s["start"], s["end"], s["category"]) for s in case["spans"]}
        predicted = {
            (incident.start, incident.end, incident.category)
            for incident in analyze_text(case["text"]).incidents
            if incident.category in CATEGORIES
        }
        expected_offsets = {(start, end) for start, end, _ in expected}
        predicted_offsets = {(start, end) for start, end, _ in predicted}
        model_flag = model(case["text"]) if model else None
        for label in (case["language"], f"{case['language']}/{case['slice']}"):
            counts = groups[label]
            count_flag(counts["rules_text"], bool(expected), bool(predicted))
            count_spans(counts["exact_offsets"], expected_offsets, predicted_offsets)
            count_spans(counts["exact_labeled_spans"], expected, predicted)
            counts["rows"]["total"] += 1
            counts["rows"]["exact"] += expected == predicted
            if model:
                count_flag(counts["model_text"], bool(expected), model_flag)
        if expected != predicted:
            errors.append({
                "id": case["id"],
                "missed": sorted(expected - predicted),
                "unexpected": sorted(predicted - expected),
            })
    return {"counts": dict(groups), "rule_errors": errors}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--holdout", type=Path, default=HOLDOUT)
    parser.add_argument("--rules-root", type=Path, default=ROOT, help="Checkout or saved backend snapshot to score.")
    parser.add_argument("--obscenity-model", type=Path, help="Local pinned model directory for the 0.5 text baseline.")
    args = parser.parse_args()

    sys.path.insert(0, str(args.rules_root.resolve()))
    from backend.rules import analyze_text

    raw = (DATA / f"{args.dataset}.jsonl").read_bytes()
    model_version, model = obscenity_scorer(args.obscenity_model) if args.obscenity_model else (None, None)
    results = evaluate(load_cases(raw, args.dataset, args.holdout), analyze_text, model)
    results["dataset_sha256"] = sha256(raw).hexdigest()
    results["detector_sha256"] = {
        name: sha256((args.rules_root / "backend" / name).read_bytes()).hexdigest()
        for name in ("rules.py", "normalization.py", "data/lexicon.json")
    }
    if model_version:
        results["obscenity_model"] = {"version": model_version, "threshold": 0.5}
    print(json.dumps(results, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
