"""Application service that turns rule and audio primitives into stable API data."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from threading import Lock
from typing import Any, Callable, Iterable, Mapping, Optional
from uuid import uuid4

from .asr import ASRError, ASRProvider, create_asr_provider
from .audio import AudioValidationError, ProsodyEvidence, decode_wav, segment_prosody
from .config import API_VERSION, CATEGORY_SCORES, HARM_THRESHOLD, MAX_INCIDENTS, MAX_TEXT_CHARACTERS, POLICY_VERSION, action_for_score, band_for_score, clamp_score
from .contracts import Incident, Signal, Summary
from .rules import analyze_text as analyze_rules_text
from .semantic import SemanticClassifier, SemanticProvider


@dataclass(frozen=True)
class AnalysisError(ValueError):
    """A validation or dependency failure safe to return from the HTTP API."""

    code: str
    message: str
    status_code: int = 422

    def __str__(self) -> str:
        return self.message


class HarmAnalysisService:
    """In-memory hybrid analysis with lazy ASR and semantic model loading."""

    def __init__(
        self,
        asr: Optional[ASRProvider] = None,
        asr_factory: Callable[[], ASRProvider] = create_asr_provider,
        semantic: Optional[SemanticProvider] = None,
        semantic_factory: Callable[[], SemanticProvider] = SemanticClassifier,
    ) -> None:
        self._asr = asr
        self._asr_factory = asr_factory
        self._asr_lock = Lock()
        self._semantic = semantic
        self._semantic_factory = semantic_factory
        self._semantic_lock = Lock()

    def provider_readiness(self) -> Mapping[str, Any]:
        try:
            provider = self._get_asr()
            readiness = provider.readiness()
            if hasattr(readiness, "to_dict"):
                return readiness.to_dict()
            return {"provider": getattr(provider, "name", "unknown"), "available": readiness.available, "detail": readiness.detail}
        except ASRError as error:
            return {"provider": "unavailable", "available": False, "detail": error.message}
        except Exception:
            return {
                "provider": "unavailable",
                "available": False,
                "detail": "The configured ASR provider is unavailable.",
            }

    def semantic_readiness(self) -> Mapping[str, Any]:
        try:
            readiness = self._get_semantic().readiness()
            if hasattr(readiness, "to_dict"):
                return readiness.to_dict()
            return {
                "provider": getattr(self._semantic, "name", "semantic"),
                "available": bool(readiness.available),
                "detail": str(readiness.detail),
            }
        except Exception:
            return {
                "provider": "semantic",
                "available": False,
                "detail": "The local semantic model is unavailable.",
            }

    def analyze_text(self, text: object, *, missing: bool = False) -> dict[str, Any]:
        self._validate_text(text, missing=missing)
        assert isinstance(text, str)
        return self._analyze_text(text)

    def analyze_legacy_text(self, text: object) -> dict[str, Any]:
        """Analyze legacy blank input as clean while retaining all other validation."""
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise AnalysisError("invalid_text", "Text must be a JSON string.", 422)
        if len(text) > MAX_TEXT_CHARACTERS:
            raise AnalysisError(
                "text_too_large",
                f"Text must not exceed {MAX_TEXT_CHARACTERS} characters.",
                413,
            )
        return self._analyze_text(text, use_semantic=bool(text.strip()))

    def _analyze_text(self, text: str, *, use_semantic: bool = True) -> dict[str, Any]:
        summary, raw_incidents, analysis_warnings = self._analyze_segment(text, use_semantic=use_semantic)
        transcript = ({"start_ms": None, "end_ms": None, "text": text, "confidence": None},)
        incidents = tuple(self._incident_payload(incident, None, None, None) for incident in raw_incidents)
        return self._response(
            input_metadata={"kind": "text", "text_length": len(text)}, summary=summary,
            transcript=transcript, incidents=incidents,
            warnings=(*analysis_warnings, "This demonstration is not a calibrated moderation decision."),
        )

    def analyze_audio(self, raw_audio: bytes) -> dict[str, Any]:
        try:
            audio = decode_wav(raw_audio)
        except AudioValidationError as error:
            raise AnalysisError(error.code, error.message, error.status_code) from error
        try:
            provider = self._get_asr()
        except ASRError as error:
            raise AnalysisError(error.code, error.message, error.status_code) from error
        except Exception as error:
            raise AnalysisError("asr_unavailable", "The configured ASR provider is unavailable.", 503) from error
        try:
            readiness = provider.readiness()
        except ASRError as error:
            raise AnalysisError(error.code, error.message, error.status_code) from error
        except Exception as error:
            raise AnalysisError("asr_unavailable", "The configured ASR provider is unavailable.", 503) from error
        if not readiness.available:
            raise AnalysisError("asr_unavailable", readiness.detail, 503)
        try:
            segments = tuple(segment for segment in provider.transcribe(audio) if segment.text.strip())
        except ASRError as error:
            raise AnalysisError(error.code, error.message, error.status_code) from error
        except Exception as error:
            raise AnalysisError("asr_processing_failed", "The ASR provider could not transcribe the supplied audio.", 502) from error
        if not segments:
            raise AnalysisError("no_speech", "No speech was recognized in the supplied audio.", 422)

        incidents: list[dict[str, Any]] = []
        summary_candidates: list[dict[str, Any]] = []
        analysis_warnings: list[str] = []
        for segment_index, segment in enumerate(segments):
            if len(segment.text) > MAX_TEXT_CHARACTERS:
                raise AnalysisError(
                    "transcript_too_large",
                    f"A transcript segment exceeded {MAX_TEXT_CHARACTERS} characters.",
                    422,
                )
            summary, raw_incidents, segment_warnings = self._analyze_segment(segment.text)
            analysis_warnings.extend(segment_warnings)
            evidence = segment_prosody(audio, segment.start_ms, segment.end_ms)
            summary_score = int(summary["score"])
            if summary["primary_category"] is not None and evidence.clipping_detected:
                summary_score = clamp_score(summary_score + 5)
            summary_candidates.append({
                "segment_index": segment_index,
                "score": summary_score,
                "primary_category": summary["primary_category"],
                "incident_count": summary["incident_count"],
            })
            for incident in raw_incidents:
                payload = self._incident_payload(incident, segment.start_ms, segment.end_ms, segment_index)
                self._apply_prosody(payload, evidence)
                incidents.append(payload)
        return self._response(
            input_metadata={"kind": "audio", "asr_provider": provider.name,
                            "duration_ms": audio.duration_ms, "sample_rate": audio.sample_rate,
                            "source_sample_rate": audio.source_sample_rate, "source_channels": audio.source_channels},
            summary=self._audio_summary(summary_candidates), transcript=tuple(segment.to_dict() for segment in segments), incidents=incidents,
            warnings=("Audio is transcribed locally in memory; recognition quality varies by language and recording conditions.",
                      "Prosody can strengthen an existing text finding but cannot create a harm finding.",
                      *tuple(dict.fromkeys(analysis_warnings))),
        )

    def analyze_audio_windows(self, windows: Iterable[tuple[int, int, bytes]]) -> dict[str, Any]:
        """Analyze recording windows and keep evidence on the original recording timeline."""
        metadata: dict[str, Any] = {"kind": "audio", "duration_ms": 0}
        transcript: list[dict[str, Any]] = []
        incidents: list[dict[str, Any]] = []
        summaries: list[dict[str, Any]] = []
        warnings: dict[str, None] = {}

        for index, (offset_ms, duration_ms, wav) in enumerate(windows):
            metadata["duration_ms"] = offset_ms + duration_ms
            try:
                result = self.analyze_audio(wav)
            except AnalysisError as error:
                if error.code in {"silent_audio", "no_speech"}:
                    continue
                raise

            metadata.update(result["input"], duration_ms=offset_ms + duration_ms)
            summaries.append({**result["summary"], "segment_index": index})
            warnings.update(dict.fromkeys(result["warnings"]))
            segment_offset = len(transcript)
            for segment in result["transcript"]:
                transcript.append({
                    **segment, "start_ms": offset_ms + segment["start_ms"], "end_ms": offset_ms + segment["end_ms"],
                })
            for incident in result["incidents"]:
                incidents.append({
                    **incident,
                    "start_ms": offset_ms + incident["start_ms"],
                    "end_ms": offset_ms + incident["end_ms"],
                    "segment_index": segment_offset + incident["segment_index"],
                })

        return self._response(
            input_metadata=metadata, summary=self._audio_summary(summaries), transcript=tuple(transcript),
            incidents=incidents, warnings=tuple(warnings),
        )

    def _get_asr(self) -> ASRProvider:
        if self._asr is None:
            with self._asr_lock:
                if self._asr is None:
                    self._asr = self._asr_factory()
        return self._asr

    def _get_semantic(self) -> SemanticProvider:
        if self._semantic is None:
            with self._semantic_lock:
                if self._semantic is None:
                    self._semantic = self._semantic_factory()
        return self._semantic

    def _analyze_segment(self, text: str, *, use_semantic: bool = True) -> tuple[dict[str, Any], list[dict[str, Any]], tuple[str, ...]]:
        analysis = analyze_rules_text(text)
        summary = analysis.summary.to_dict()
        incidents = [incident.to_dict() for incident in analysis.incidents]
        warnings = list(analysis.warnings)
        if not use_semantic:
            return summary, incidents, tuple(warnings)
        try:
            provider = self._get_semantic()
            prediction = provider.predict(text).to_dict()
        except Exception:
            prediction = {"available": False, "provider": getattr(self._semantic, "name", None)}

        if not prediction.get("available"):
            if prediction.get("detail"):
                warnings.append(str(prediction["detail"]))
            if prediction.get("provider") == "multilingual_toxicity":
                warnings.append("Incomplete coverage. The multilingual model could not evaluate this segment. The result uses rules only.")
            else:
                warnings.append("Semantic model unavailable; deterministic rules were used.")
            return summary, incidents, tuple(warnings)
        category = prediction.get("category")
        model_version = prediction.get("model_version")
        if model_version:
            warnings.append(f"Multilingual model: {model_version}.")
            warnings.append("The multilingual model has no labels for sexual harassment or self-harm encouragement. Rules still check these categories.")
        if not prediction.get("abusive"):
            return summary, incidents, tuple(warnings)

        semantic_signal = self._semantic_signal(text, prediction)
        if summary["harm_detected"] and incidents:
            incidents[0]["signals"] = [*incidents[0]["signals"], semantic_signal.to_dict()]
            incidents[0]["explanation"] += " The local semantic model supplied supporting abuse evidence."
        else:
            category = category or "demeaning_insult"
            score = min(CATEGORY_SCORES[category], CATEGORY_SCORES["demeaning_insult"])
            explanation = "The local semantic model detected abusive or demeaning language without requiring profanity."
            if model_version:
                explanation = "The multilingual model flagged this entire segment for review."
            incidents.insert(0, Incident(
                quote=text,
                category=category,
                score=score,
                band=band_for_score(score),
                action=action_for_score(score),
                explanation=explanation,
                signals=(semantic_signal,),
                start=0,
                end=len(text),
            ).to_dict())
            summary = Summary(
                score=score,
                band=band_for_score(score),
                primary_category=category,
                harm_detected=True,
                abusive=True,
                incident_count=int(summary["incident_count"]) + 1,
            ).to_dict()
        if len(incidents) > MAX_INCIDENTS:
            del incidents[MAX_INCIDENTS:]
            warnings.append(f"Incident output was truncated to {MAX_INCIDENTS} matches.")
        warnings.append("Semantic probability is supporting evidence and is not the policy harm score.")
        return summary, incidents, tuple(warnings)

    @staticmethod
    def _semantic_signal(text: str, prediction: Mapping[str, Any]) -> Signal:
        if prediction.get("model_version"):
            return Signal(
                rule_id=f"semantic.{prediction['provider']}",
                kind="semantic",
                matched_text=text,
                start=0,
                end=len(text),
                details={
                    "probability": str(round(float(prediction["abusive_probability"]), 6)),
                    "predicted_category": str(prediction["category"]),
                    "model_version": str(prediction["model_version"]),
                    "span_kind": "whole_segment",
                    "policy_version": POLICY_VERSION,
                },
            )
        evidence = prediction.get("evidence") or []
        feature_summary = " | ".join(
            f"{item.get('ngram', '')}:{float(item.get('contribution', 0.0)):.4f}"
            for item in evidence[:5]
        )
        probability = float(prediction["abusive_probability"])
        return Signal(
            rule_id="semantic.char_tfidf_logistic",
            kind="semantic",
            matched_text=text,
            start=0,
            end=len(text),
            details={
                "probability": str(round(probability, 6)),
                "top_features": feature_summary,
                "policy_version": POLICY_VERSION,
            },
        )

    @staticmethod
    def _validate_text(text: object, *, missing: bool) -> None:
        if missing:
            raise AnalysisError("missing_text", "JSON body must include a text field.", 422)
        if not isinstance(text, str):
            raise AnalysisError("invalid_text", "Text must be a JSON string.", 422)
        if len(text) > MAX_TEXT_CHARACTERS:
            raise AnalysisError(
                "text_too_large",
                f"Text must not exceed {MAX_TEXT_CHARACTERS} characters.",
                413,
            )
        if not text.strip():
            raise AnalysisError("empty_text", "Text must not be empty.", 422)

    @staticmethod
    def _incident_payload(incident: Mapping[str, Any], start_ms: Optional[int], end_ms: Optional[int], segment_index: Optional[int]) -> dict[str, Any]:
        payload = dict(incident)
        payload.update(start_ms=start_ms, end_ms=end_ms, segment_index=segment_index)
        return payload

    @staticmethod
    def _apply_prosody(incident: dict[str, Any], evidence: ProsodyEvidence) -> None:
        if not evidence.clipping_detected:
            return
        original_score = int(incident["score"])
        adjusted_score = clamp_score(original_score + 5)
        incident.update(score=adjusted_score, band=band_for_score(adjusted_score), action=action_for_score(adjusted_score))
        incident["signals"] = [*incident["signals"], {
            "rule_id": "audio.prosody.clipping", "kind": "prosody", "matched_text": "", "start": 0, "end": 0,
            "details": {
                "modifier": str(adjusted_score - original_score),
                "clipping_ratio": str(round(evidence.clipping_ratio, 4)),
                "rms_dbfs": str(evidence.rms_dbfs),
                "peak_dbfs": str(evidence.peak_dbfs),
            },
        }]

    @staticmethod
    def _audio_summary(candidates: list[dict[str, Any]]) -> dict[str, Any]:
        candidates = [candidate for candidate in candidates if candidate["primary_category"] is not None]
        if not candidates:
            return Summary(0, "none", None, False, False, 0).to_dict()
        primary = max(candidates, key=lambda item: (int(item["score"]), -int(item["segment_index"])))
        score = int(primary["score"])
        harm_detected = score >= HARM_THRESHOLD
        return Summary(
            score=score,
            band=band_for_score(score),
            primary_category=primary["primary_category"],
            harm_detected=harm_detected,
            abusive=harm_detected,
            incident_count=sum(int(candidate["incident_count"]) for candidate in candidates),
        ).to_dict()

    @staticmethod
    def _response(*, input_metadata: Mapping[str, Any], summary: Mapping[str, Any], transcript: tuple[dict[str, Any], ...], incidents: tuple[dict[str, Any], ...] | list[dict[str, Any]], warnings: tuple[str, ...]) -> dict[str, Any]:
        return {"analysis_id": str(uuid4()), "api_version": API_VERSION, "policy_version": POLICY_VERSION,
                "input": dict(input_metadata), "summary": dict(summary), "transcript": list(transcript),
                "incidents": list(incidents), "insights": HarmAnalysisService._insights(incidents), "warnings": list(warnings)}

    @staticmethod
    def _insights(incidents: tuple[dict[str, Any], ...] | list[dict[str, Any]]) -> dict[str, Any]:
        categories = Counter(str(incident["category"]) for incident in incidents)
        signals = Counter(signal["kind"] for incident in incidents for signal in incident["signals"])
        highest = max(incidents, key=lambda incident: int(incident["score"]), default=None)
        return {"category_counts": dict(sorted(categories.items())), "signal_counts": dict(sorted(signals.items())),
                "highest_risk_segment": None if highest is None else {"segment_index": highest["segment_index"], "start_ms": highest["start_ms"], "end_ms": highest["end_ms"], "score": highest["score"]}}


def legacy_text_payload(canonical: Mapping[str, Any]) -> dict[str, Any]:
    """Adapt a canonical result to the former Python/frontend response keys."""
    summary = canonical["summary"]
    labels = [{"label": incident["category"], "score": round(int(incident["score"]) / 100.0, 3)} for incident in canonical["incidents"]]
    return {"text": canonical["transcript"][0]["text"], "abusive": summary["abusive"],
            "matched_labels": labels if summary["abusive"] else [], "all_scores": labels,
            "max_score": round(int(summary["score"]) / 100.0, 3), "top_label": summary["primary_category"] or "clean",
            "analysis": dict(canonical)}
