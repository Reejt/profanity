#!/usr/bin/env python3
"""Compatibility CLI and Python facade over the deterministic text service."""

from __future__ import annotations

import argparse
import json
from typing import Dict, List

from backend.service import HarmAnalysisService, legacy_text_payload


DEFAULT_MODEL = "deterministic-rules-v1"
NON_ABUSIVE_LABELS = {"clean", "non_toxic", "non-toxic", "not_toxic", "not toxic", "neutral", "none"}
_DETECTOR_CACHE: dict[tuple[str, int], HarmAnalysisService] = {}


def get_detector(model_name: str = DEFAULT_MODEL, device: int = -1) -> HarmAnalysisService:
    """Return the deterministic detector, rejecting obsolete model/device knobs."""
    if model_name != DEFAULT_MODEL:
        raise ValueError("Custom model names are unsupported; this facade uses deterministic-rules-v1.")
    if device != -1:
        raise ValueError("Device selection is unsupported by the deterministic rules detector.")
    key = (model_name, device)
    if key not in _DETECTOR_CACHE:
        _DETECTOR_CACHE[key] = HarmAnalysisService()
    return _DETECTOR_CACHE[key]


def detect_abuse(text: str, model_name: str = DEFAULT_MODEL, threshold: float = 0.65, device: int = -1) -> Dict:
    return detect_abuse_with_detector(get_detector(model_name, device), text, threshold)


def detect_abuse_with_detector(detector, text: str, threshold: float = 0.65) -> Dict:
    return analyze_texts(detector, [text], threshold=threshold, batch_size=1)[0]


def analyze_texts(detector, texts: List[str], threshold: float = 0.65, batch_size: int = 8) -> List[Dict]:
    """Analyze texts while retaining the former public callable and result keys."""
    if isinstance(detector, HarmAnalysisService):
        return [legacy_text_payload(detector.analyze_text(text)) for text in texts]
    if not callable(detector):
        raise TypeError("detector must be a HarmAnalysisService or callable legacy detector")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    results: List[Dict] = []
    for offset in range(0, len(texts), batch_size):
        batch = texts[offset : offset + batch_size]
        predictions = detector(batch)
        for text, prediction in zip(batch, predictions):
            all_scores = [
                {"label": item["label"], "score": float(item["score"])}
                for item in _normalize_prediction(prediction)
            ]
            if not all_scores:
                raise ValueError("detector returned no label scores")
            top = max(all_scores, key=lambda item: item["score"])
            matched = [
                item for item in all_scores
                if item["score"] >= threshold and item["label"].lower() not in NON_ABUSIVE_LABELS
            ]
            results.append({
                "text": text,
                "abusive": bool(matched),
                "matched_labels": matched,
                "all_scores": all_scores,
                "max_score": top["score"],
                "top_label": top["label"],
            })
    return results


def _normalize_prediction(prediction) -> List[Dict]:
    """Normalize the result shapes accepted by the former transformers facade."""
    if isinstance(prediction, dict):
        if "label" in prediction and "score" in prediction:
            return [prediction]
        raise TypeError(f"Unexpected prediction dict shape: {prediction!r}")
    if isinstance(prediction, list):
        if not prediction:
            return []
        if isinstance(prediction[0], dict):
            return prediction
        if isinstance(prediction[0], list):
            flattened: List[Dict] = []
            for item in prediction:
                flattened.extend(_normalize_prediction(item))
            return flattened
    raise TypeError(f"Unexpected prediction type: {type(prediction)!r} -> {prediction!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Detect abuse with local deterministic rules.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", "-t", nargs="+", help="Text(s) to analyze.")
    group.add_argument("--input-file", "-i", help="Input file with one text per line.")
    parser.add_argument("--threshold", "-T", type=float, default=0.65, help="Retained for compatibility.")
    parser.add_argument("--batch-size", "-b", type=int, default=8, help="Retained for compatibility.")
    parser.add_argument("--model", "-m", default=DEFAULT_MODEL, help="Retained for compatibility.")
    parser.add_argument("--device", "-d", type=int, default=-1, help="Retained for compatibility.")
    parser.add_argument("--output-json", "-o", help="Write JSON Lines output to this file.")
    args = parser.parse_args()

    texts = args.text
    if args.input_file:
        with open(args.input_file, encoding="utf-8") as source:
            texts = [line.rstrip("\n") for line in source if line.strip()]
    results = analyze_texts(get_detector(args.model, args.device), texts, args.threshold, args.batch_size)
    for result in results:
        print(json.dumps(result, ensure_ascii=False))
    if args.output_json:
        with open(args.output_json, "w", encoding="utf-8") as output:
            for result in results:
                output.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
