"""Application service that turns rule and audio primitives into stable API data."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from threading import Lock
from typing import Any, Callable, Mapping, Optional
from uuid import uuid4

from .asr import ASRError, ASRProvider, create_asr_provider
from .audio import AudioValidationError, ProsodyEvidence, decode_wav, segment_prosody
from .config import API_VERSION, HARM_THRESHOLD, MAX_TEXT_CHARACTERS, POLICY_VERSION, action_for_score, band_for_score, clamp_score
from .contracts import Summary
from .rules import analyze_text as analyze_rules_text


@dataclass(frozen=True)
class AnalysisError(ValueError):
    """A validation or dependency failure safe to return from the HTTP API."""

    code: str
    message: str
    status_code: int = 422

    def __str__(self) -> str:
        return self.message


class HarmAnalysisService:
    """Stateless in-memory analysis service with lazy ASR provider construction."""

    def __init__(self, asr: Optional[ASRProvider] = None, asr_factory: Callable[[], ASRProvider] = create_asr_provider) -> None:
        self._asr = asr
        self._asr_factory = asr_factory
        self._asr_lock = Lock()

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
        return self._analyze_text(text)

    def _analyze_text(self, text: str) -> dict[str, Any]:
        analysis = analyze_rules_text(text)
        transcript = ({"start_ms": None, "end_ms": None, "text": text, "confidence": None},)
        incidents = tuple(self._incident_payload(incident.to_dict(), None, None, None) for incident in analysis.incidents)
        return self._response(
            input_metadata={"kind": "text", "text_length": len(text)}, summary=analysis.summary.to_dict(),
            transcript=transcript, incidents=incidents,
            warnings=(*analysis.warnings, "This deterministic demonstration is not a calibrated moderation decision."),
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
        for segment_index, segment in enumerate(segments):
            if len(segment.text) > MAX_TEXT_CHARACTERS:
                raise AnalysisError(
                    "transcript_too_large",
                    f"A transcript segment exceeded {MAX_TEXT_CHARACTERS} characters.",
                    422,
                )
            analysis = analyze_rules_text(segment.text)
            evidence = segment_prosody(audio, segment.start_ms, segment.end_ms)
            summary_score = int(analysis.summary.score)
            if analysis.summary.primary_category is not None and evidence.clipping_detected:
                summary_score = clamp_score(summary_score + 5)
            summary_candidates.append({
                "segment_index": segment_index,
                "score": summary_score,
                "primary_category": analysis.summary.primary_category,
                "incident_count": analysis.summary.incident_count,
            })
            for incident in analysis.incidents:
                payload = self._incident_payload(incident.to_dict(), segment.start_ms, segment.end_ms, segment_index)
                self._apply_prosody(payload, evidence)
                incidents.append(payload)
        return self._response(
            input_metadata={"kind": "audio", "asr_provider": provider.name,
                            "duration_ms": audio.duration_ms, "sample_rate": audio.sample_rate,
                            "source_sample_rate": audio.source_sample_rate, "source_channels": audio.source_channels},
            summary=self._audio_summary(summary_candidates), transcript=tuple(segment.to_dict() for segment in segments), incidents=incidents,
            warnings=("Audio is transcribed locally in memory; recognition quality varies by language and recording conditions.",
                      "Prosody can strengthen an existing text finding but cannot create a harm finding."),
        )

    def _get_asr(self) -> ASRProvider:
        if self._asr is None:
            with self._asr_lock:
                if self._asr is None:
                    self._asr = self._asr_factory()
        return self._asr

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
