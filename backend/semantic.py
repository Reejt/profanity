"""Local character n-gram semantic classifier and training helpers.

The classifier is deliberately narrow: it supplies binary abuse evidence while
the deterministic policy remains responsible for harm category and severity.
Scikit-learn and joblib are imported lazily so the base application can still
start and fall back to rules when the optional artifact is unavailable.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from heapq import nlargest
from pathlib import Path
from threading import Lock
from tempfile import NamedTemporaryFile
from typing import Any, Dict, Mapping, Optional, Protocol


ARTIFACT_VERSION = "semantic-harm/v1"
DEFAULT_THRESHOLD = 0.55
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / ".models" / "semantic-harm.joblib"


class SemanticTrainingError(ValueError):
    """Raised when semantic training data cannot produce a valid model."""


@dataclass(frozen=True)
class SemanticReadiness:
    available: bool
    detail: str
    provider: str = "semantic"
    model_version: Optional[str] = None
    threshold: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "detail": self.detail,
            "provider": self.provider,
            "model_version": self.model_version,
            "threshold": self.threshold,
        }


@dataclass(frozen=True)
class SemanticPrediction:
    available: bool
    abusive_probability: Optional[float]
    abusive: Optional[bool]
    evidence: tuple[Mapping[str, Any], ...]
    provider: str = "semantic"
    category: Optional[str] = None
    model_version: Optional[str] = None
    detail: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "available": self.available,
            "provider": self.provider,
            "abusive_probability": self.abusive_probability,
            "abusive": self.abusive,
            "evidence": [dict(item) for item in self.evidence],
            "category": self.category,
            "model_version": self.model_version,
            "detail": self.detail,
        }


class SemanticProvider(Protocol):
    """Injectable semantic inference boundary used by the service and tests."""

    name: str

    def readiness(self) -> SemanticReadiness:
        ...

    def predict(self, text: str) -> SemanticPrediction:
        ...


class SemanticClassifier:
    """Lazy, reusable reader for a trusted locally trained model artifact."""

    name = "semantic"

    def __init__(self, artifact_path: Path | str = DEFAULT_MODEL_PATH, threshold: Optional[float] = None) -> None:
        if threshold is not None and not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1")
        self.artifact_path = Path(artifact_path)
        self._threshold_override = threshold
        self._artifact: Optional[Mapping[str, Any]] = None
        self._feature_names: Optional[Any] = None
        self._abusive_index: Optional[int] = None
        self._load_attempted = False
        self._last_failed_signature: Optional[tuple[int, int, int]] = None
        self._load_lock = Lock()

    @property
    def threshold(self) -> Optional[float]:
        if self._threshold_override is not None:
            return self._threshold_override
        if self._artifact is None:
            return None
        return float(self._artifact["threshold"])

    def readiness(self) -> SemanticReadiness:
        if not self._load():
            return SemanticReadiness(False, "The local semantic model is unavailable.")
        return SemanticReadiness(
            True,
            "ready",
            model_version=str(self._artifact["artifact_version"]),
            threshold=self.threshold,
        )

    def predict(self, text: str) -> SemanticPrediction:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not self._load():
            return SemanticPrediction(False, None, None, ())

        artifact = self._artifact
        assert artifact is not None
        vectorizer = artifact["vectorizer"]
        classifier = artifact["classifier"]
        features = vectorizer.transform([text])
        abusive_index = self._abusive_index
        feature_names = self._feature_names
        assert abusive_index is not None and feature_names is not None
        probability = float(classifier.predict_proba(features)[0][abusive_index])
        threshold = self.threshold
        assert threshold is not None
        return SemanticPrediction(
            True,
            round(probability, 6),
            probability >= threshold,
            self._evidence(feature_names, classifier, features, abusive_index),
        )

    def _load(self) -> bool:
        if self._artifact is not None:
            return True
        signature = self._artifact_signature()
        if self._load_attempted and signature == self._last_failed_signature:
            return False
        with self._load_lock:
            if self._artifact is not None:
                return True
            signature = self._artifact_signature()
            if self._load_attempted and signature == self._last_failed_signature:
                return False
            try:
                import joblib

                artifact = joblib.load(self.artifact_path)
                self._validate_artifact(artifact)
                self._artifact = artifact
                self._feature_names = artifact["vectorizer"].get_feature_names_out()
                self._abusive_index = list(artifact["classifier"].classes_).index(1)
                self._last_failed_signature = None
            except Exception:
                self._artifact = None
                self._feature_names = None
                self._abusive_index = None
                self._last_failed_signature = signature
            finally:
                self._load_attempted = True
        return self._artifact is not None

    def _artifact_signature(self) -> Optional[tuple[int, int, int]]:
        try:
            stat = self.artifact_path.stat()
        except OSError:
            return None
        return stat.st_ino, stat.st_size, stat.st_mtime_ns

    @staticmethod
    def _validate_artifact(artifact: object) -> None:
        if not isinstance(artifact, dict):
            raise ValueError("invalid semantic artifact")
        if artifact.get("artifact_version") != ARTIFACT_VERSION:
            raise ValueError("unsupported semantic artifact version")
        threshold = artifact.get("threshold")
        if not isinstance(threshold, (float, int)) or not 0.0 <= float(threshold) <= 1.0:
            raise ValueError("invalid semantic artifact threshold")
        vectorizer = artifact.get("vectorizer")
        classifier = artifact.get("classifier")
        if not callable(getattr(vectorizer, "transform", None)):
            raise ValueError("invalid semantic vectorizer")
        if not callable(getattr(classifier, "predict_proba", None)):
            raise ValueError("invalid semantic classifier")
        if 1 not in tuple(getattr(classifier, "classes_", ())):
            raise ValueError("semantic classifier has no abusive class")

    @staticmethod
    def _evidence(names: Any, classifier: Any, features: Any, abusive_index: int) -> tuple[Mapping[str, Any], ...]:
        coefficients = classifier.coef_[abusive_index if len(classifier.coef_) > 1 else 0]
        row = features.getrow(0)
        ranked = nlargest(
            5,
            (
                (int(index), float(coefficients[index]), float(value * coefficients[index]))
                for index, value in zip(row.indices, row.data)
            ),
            key=lambda item: (abs(item[2]), item[2], str(names[item[0]])),
        )
        return tuple(
            {
                "ngram": str(names[index]),
                "weight": round(weight, 6),
                "contribution": round(contribution, 6),
            }
            for index, weight, contribution in ranked
        )


def train_semantic_model(
    dataset_path: Path | str,
    artifact_path: Path | str,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
    threshold: float = 0.5,
) -> Dict[str, Any]:
    """Train, evaluate, then persist a versioned char TF-IDF classifier."""
    if not 0.0 < test_size < 1.0:
        raise SemanticTrainingError("dataset test_size must be between 0 and 1")
    if not 0.0 <= threshold <= 1.0:
        raise SemanticTrainingError("dataset threshold must be between 0 and 1")
    texts, labels = _read_dataset(Path(dataset_path))

    try:
        import joblib
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
        from sklearn.model_selection import train_test_split
    except ImportError as error:
        raise SemanticTrainingError("semantic model dependencies are not installed") from error

    try:
        train_texts, holdout_texts, train_labels, holdout_labels = train_test_split(
            texts,
            labels,
            test_size=test_size,
            random_state=random_state,
            stratify=labels,
        )
    except ValueError as error:
        raise SemanticTrainingError("dataset is too small for a stratified holdout") from error

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        lowercase=True,
        sublinear_tf=True,
        max_features=50_000,
    )
    train_features = vectorizer.fit_transform(train_texts)
    classifier = LogisticRegression(
        class_weight="balanced",
        C=2.0,
        max_iter=1_000,
        random_state=random_state,
        solver="liblinear",
    )
    classifier.fit(train_features, train_labels)
    holdout_probabilities = classifier.predict_proba(vectorizer.transform(holdout_texts))[:, 1]
    holdout_predictions = [int(probability >= threshold) for probability in holdout_probabilities]
    metrics = {
        "accuracy": round(float(accuracy_score(holdout_labels, holdout_predictions)), 4),
        "precision": round(float(precision_score(holdout_labels, holdout_predictions, zero_division=0)), 4),
        "recall": round(float(recall_score(holdout_labels, holdout_predictions, zero_division=0)), 4),
        "f1": round(float(f1_score(holdout_labels, holdout_predictions, zero_division=0)), 4),
    }

    # Refit on all reviewed rows after measuring the held-out split.
    vectorizer.fit(texts)
    classifier.fit(vectorizer.transform(texts), labels)
    artifact = {
        "artifact_version": ARTIFACT_VERSION,
        "threshold": float(threshold),
        "vectorizer": vectorizer,
        "classifier": classifier,
        "metadata": {
            "training_rows": len(texts),
            "class_counts": {"clean": labels.count(0), "abusive": labels.count(1)},
            "random_state": random_state,
            "ngram_range": [3, 5],
            "regularization_c": 2.0,
        },
    }
    destination = Path(artifact_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
        delete=False,
    ) as temporary_file:
        temporary = Path(temporary_file.name)
    try:
        joblib.dump(artifact, temporary)
        temporary.replace(destination)
    finally:
        if temporary.exists():
            temporary.unlink()

    return {
        "artifact_version": ARTIFACT_VERSION,
        "threshold": float(threshold),
        "train_rows": len(train_texts),
        "holdout_rows": len(holdout_texts),
        "class_counts": artifact["metadata"]["class_counts"],
        "metrics": metrics,
        "artifact_path": str(destination.resolve()),
    }


def _read_dataset(dataset_path: Path) -> tuple[list[str], list[int]]:
    try:
        with dataset_path.open(newline="", encoding="utf-8") as source:
            reader = csv.DictReader(source)
            if reader.fieldnames is None or not {"text", "label"}.issubset(reader.fieldnames):
                raise SemanticTrainingError("dataset must contain text and label columns")
            rows = list(reader)
    except (OSError, UnicodeError, csv.Error) as error:
        raise SemanticTrainingError("dataset could not be read") from error

    texts: list[str] = []
    labels: list[int] = []
    seen: dict[str, int] = {}
    for row in rows:
        raw_text = row.get("text")
        raw_label = row.get("label")
        if not isinstance(raw_text, str) or not isinstance(raw_label, str):
            raise SemanticTrainingError("dataset contains an empty text or invalid label")
        text = raw_text.strip()
        raw_label = raw_label.strip()
        if not text or raw_label not in {"0", "1"}:
            raise SemanticTrainingError("dataset contains an empty text or invalid label")
        label = int(raw_label)
        key = " ".join(text.casefold().split())
        if key in seen and seen[key] != label:
            raise SemanticTrainingError("dataset contains a conflicting duplicate example")
        if key in seen:
            continue
        seen[key] = label
        texts.append(text)
        labels.append(label)

    if not texts:
        raise SemanticTrainingError("dataset contains no examples")
    if set(labels) != {0, 1}:
        raise SemanticTrainingError("dataset must contain both classes")
    if min(labels.count(0), labels.count(1)) < 2:
        raise SemanticTrainingError("dataset needs at least two examples from both classes")
    return texts, labels
