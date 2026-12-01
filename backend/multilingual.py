"""Offline inference for the pinned multilingual toxicity candidate."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from math import exp, isfinite
from pathlib import Path
from threading import Lock
from typing import Any, Optional

from .semantic import SemanticPrediction, SemanticReadiness


MODEL_ID = "Horizon-Labs/multilingual-toxicity-small"
REVISION = "4742b1ba339a57dfd0af47c47bcb51dda7a39441"
MODEL_VERSION = f"{MODEL_ID}@{REVISION}"
DEFAULT_PATH = Path(__file__).resolve().parents[1] / ".models" / "multilingual-toxicity-small"
FILES = {
    "config.json": "cfd6935691cc4225216fa04d32cca9669d85521d36da74c6ff42d7aa00da4365",
    "tokenizer.json": "4379fe7f4a7af10b1ac15ffc8ae90f446f92082393699e9dd54b8c3b5ec0abad",
    "onnx/model_quantized.onnx": "44d470dcb255c3b369dcfb2b0bab12610513e5cca635325ea86bf104a14f0080",
}
CATEGORIES = {
    "insult": "demeaning_insult",
    "threat": "threat",
    "identity_attack": "identity_attack",
}
UNSUPPORTED = ("sexual_harassment", "self_harm_encouragement")
THRESHOLD = 0.5
MAX_TOKENS = 256


def verify_files(path: Path) -> None:
    for filename, expected in FILES.items():
        digest = sha256()
        with (path / filename).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {filename}")


@dataclass(frozen=True)
class MultilingualReadiness(SemanticReadiness):
    def to_dict(self) -> dict[str, Any]:
        return {
            **super().to_dict(),
            "supported_categories": list(CATEGORIES.values()),
            "unsupported_categories": list(UNSUPPORTED),
        }


class MultilingualClassifier:
    """Map only compatible model labels to harm categories."""

    name = "multilingual_toxicity"

    def __init__(self, model_path: Path = DEFAULT_PATH) -> None:
        self.model_path = model_path
        self._model = None
        self._attempted = False
        self._lock = Lock()

    def readiness(self) -> SemanticReadiness:
        ready = self._load() is not None
        return MultilingualReadiness(
            ready, "ready" if ready else "The local multilingual model is unavailable.",
            self.name, MODEL_VERSION, THRESHOLD,
        )

    def predict(self, text: str) -> SemanticPrediction:
        model = self._load()
        if model is None:
            return SemanticPrediction(False, None, None, (), self.name)

        import numpy as np

        tokenizer, session, indexes = model
        encoding = tokenizer.encode(text)
        if len(encoding.ids) > MAX_TOKENS:
            return SemanticPrediction(
                False, None, None, (), self.name,
                detail=f"Input exceeds the multilingual model limit of {MAX_TOKENS} tokens.",
            )
        inputs = {
            "input_ids": np.asarray([encoding.ids], dtype=np.int64),
            "attention_mask": np.asarray([encoding.attention_mask], dtype=np.int64),
        }
        logits = session.run(["logits"], inputs)[0][0]
        scores = {category: self._probability(float(logits[index])) for category, index in indexes.items()}
        category = max(scores, key=scores.__getitem__)
        score = scores[category]
        return SemanticPrediction(
            True, score, score >= THRESHOLD, (), self.name,
            category=category if score >= THRESHOLD else None,
            model_version=MODEL_VERSION,
        )

    @staticmethod
    def _probability(logit: float) -> float:
        if not isfinite(logit):
            raise ValueError("Invalid multilingual model output")
        return 1.0 / (1.0 + exp(-max(-100.0, min(100.0, logit))))

    def _load(self) -> Optional[tuple]:
        with self._lock:
            if self._attempted:
                return self._model
            self._attempted = True
            try:
                verify_files(self.model_path)
                import onnxruntime as ort
                from tokenizers import Tokenizer

                config = json.loads((self.model_path / "config.json").read_text(encoding="utf-8"))
                indexes = {category: config["label2id"][label] for label, category in CATEGORIES.items()}
                tokenizer = Tokenizer.from_file(str(self.model_path / "tokenizer.json"))
                tokenizer.no_truncation()  # Report incomplete coverage instead of silently dropping the tail.
                options = ort.SessionOptions()
                options.intra_op_num_threads = 2
                session = ort.InferenceSession(
                    str(self.model_path / "onnx/model_quantized.onnx"),
                    sess_options=options,
                    providers=["CPUExecutionProvider"],
                )
                self._model = tokenizer, session, indexes
            except Exception:
                return None
            return self._model
