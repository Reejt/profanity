"""Offline ASR provider interfaces with lazy optional dependencies."""

from __future__ import annotations

from dataclasses import dataclass
import importlib
from pathlib import Path
from threading import Lock
from typing import Optional, Protocol, Sequence, Tuple

from .audio import NormalizedAudio


_FASTER_WHISPER_REQUIRED_FILES = ("config.json", "model.bin", "tokenizer.json")
ASR_MODELS_DIR = Path(__file__).resolve().parents[1] / ".models"
DEFAULT_ASR_MODEL = "turbo"
DEFAULT_ASR_MODEL_PATH = ASR_MODELS_DIR / f"faster-whisper-{DEFAULT_ASR_MODEL}"


def _is_faster_whisper_model_path(path: Optional[Path]) -> bool:
    return path is not None and path.is_dir() and all(
        (path / filename).is_file() for filename in _FASTER_WHISPER_REQUIRED_FILES
    )


def default_asr_model_path() -> Path:
    legacy_path = ASR_MODELS_DIR / "faster-whisper-small"
    if _is_faster_whisper_model_path(DEFAULT_ASR_MODEL_PATH) or not _is_faster_whisper_model_path(legacy_path):
        return DEFAULT_ASR_MODEL_PATH
    return legacy_path


class ASRError(RuntimeError):
    """Base ASR error carrying stable HTTP mapping intent."""

    def __init__(self, code: str, message: str, status_code: int = 503) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


class ASRUnavailableError(ASRError):
    def __init__(self, message: str) -> None:
        super().__init__("asr_unavailable", message, 503)


class ASRProcessingError(ASRError):
    def __init__(self, message: str) -> None:
        super().__init__("asr_processing_failed", message, 502)


@dataclass(frozen=True)
class TranscriptSegment:
    start_ms: int
    end_ms: int
    text: str
    confidence: Optional[float] = None

    def __post_init__(self) -> None:
        if self.start_ms < 0 or self.end_ms < self.start_ms:
            raise ValueError("Transcript segment timestamps must be ordered non-negative values.")

    def to_dict(self) -> dict:
        return {
            "start_ms": self.start_ms,
            "end_ms": self.end_ms,
            "text": self.text,
            "confidence": self.confidence,
        }


@dataclass(frozen=True)
class ProviderReadiness:
    provider: str
    available: bool
    detail: str

    def to_dict(self) -> dict:
        return {
            "provider": self.provider,
            "available": self.available,
            "detail": self.detail,
        }


class ASRProvider(Protocol):
    name: str

    def transcribe(self, audio: NormalizedAudio) -> Tuple[TranscriptSegment, ...]:
        """Return timestamped transcript segments for normalized PCM audio."""

    def readiness(self) -> ProviderReadiness:
        """Report whether a provider can service a transcription request."""


class FakeASR:
    """Deterministic, in-memory ASR implementation for tests and local demos."""

    name = "fake"

    def __init__(self, segments: Sequence[TranscriptSegment] = ()) -> None:
        self._segments = tuple(segments)

    def transcribe(self, audio: NormalizedAudio) -> Tuple[TranscriptSegment, ...]:
        return self._segments

    def readiness(self) -> ProviderReadiness:
        return ProviderReadiness(self.name, True, "Deterministic test provider is ready.")


class PocketSphinxASR:
    """Offline English PocketSphinx provider, imported and initialized only on use."""

    name = "pocketsphinx"

    def readiness(self) -> ProviderReadiness:
        try:
            importlib.import_module("pocketsphinx")
        except ImportError:
            return ProviderReadiness(
                self.name, False, "PocketSphinx is not installed in this environment."
            )
        except Exception:
            return ProviderReadiness(
                self.name, False, "PocketSphinx could not be initialized in this environment."
            )
        return ProviderReadiness(
            self.name,
            True,
            "PocketSphinx is available for offline English recognition; Hinglish coverage is not claimed.",
        )

    def transcribe(self, audio: NormalizedAudio) -> Tuple[TranscriptSegment, ...]:
        try:
            pocketsphinx = importlib.import_module("pocketsphinx")
        except ImportError as error:
            raise ASRUnavailableError("PocketSphinx is not installed in this environment.") from error

        try:
            config = pocketsphinx.Config()
            config.set_float("-samprate", float(audio.sample_rate))
            decoder = pocketsphinx.Decoder(config)
            decoder.start_utt()
            decoder.process_raw(audio.pcm16, False, True)
            decoder.end_utt()
            hypothesis = decoder.hyp()
        except Exception as error:
            raise ASRProcessingError("PocketSphinx could not transcribe the supplied audio.") from error

        if hypothesis is None or not hypothesis.hypstr.strip():
            return ()
        return (
            TranscriptSegment(
                start_ms=0,
                end_ms=audio.duration_ms,
                text=hypothesis.hypstr.strip(),
                confidence=None,
            ),
        )


class FasterWhisperASR:
    """Local-only Faster-Whisper provider; it never downloads a model at request time."""

    name = "faster_whisper"

    def __init__(self, model_path: Path) -> None:
        self.model_path = Path(model_path)
        self._model = None
        self._model_lock = Lock()

    def readiness(self) -> ProviderReadiness:
        if not _is_faster_whisper_model_path(self.model_path):
            return ProviderReadiness(self.name, False, "Configured Faster-Whisper model path is missing.")
        try:
            importlib.import_module("faster_whisper")
            importlib.import_module("numpy")
        except ImportError:
            return ProviderReadiness(
                self.name, False, "Faster-Whisper and NumPy must be installed for this provider."
            )
        except Exception:
            return ProviderReadiness(
                self.name, False, "Faster-Whisper could not be initialized in this environment."
            )
        return ProviderReadiness(
            self.name, True, f"Local Faster-Whisper model is available: {self.model_path.name}."
        )

    def transcribe(self, audio: NormalizedAudio) -> Tuple[TranscriptSegment, ...]:
        if not _is_faster_whisper_model_path(self.model_path):
            raise ASRUnavailableError("Configured Faster-Whisper model path is missing.")
        try:
            faster_whisper = importlib.import_module("faster_whisper")
            numpy = importlib.import_module("numpy")
        except ImportError as error:
            raise ASRUnavailableError(
                "Faster-Whisper and NumPy must be installed for this provider."
            ) from error

        try:
            waveform = numpy.frombuffer(audio.pcm16, dtype=numpy.dtype("<i2")).astype(numpy.float32)
            waveform /= 32768.0
            model = self._get_model(faster_whisper)
            segments, _ = model.transcribe(waveform, vad_filter=True)
            return tuple(
                TranscriptSegment(
                    start_ms=max(0, int(round(segment.start * 1000))),
                    end_ms=max(0, int(round(segment.end * 1000))),
                    text=segment.text.strip(),
                    confidence=None,
                )
                for segment in segments
                if segment.text.strip()
            )
        except Exception as error:
            raise ASRProcessingError("Faster-Whisper could not transcribe the supplied audio.") from error

    def _get_model(self, faster_whisper):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    self._model = faster_whisper.WhisperModel(
                        str(self.model_path),
                        device="cpu",
                        compute_type="int8",
                        local_files_only=True,
                    )
        return self._model


def create_asr_provider(provider: str = "auto", model_path: Optional[Path] = None) -> ASRProvider:
    """Construct a provider without importing models or permitting network downloads."""
    provider_name = provider.strip().lower()
    local_model = Path(model_path).expanduser() if model_path is not None else None

    if provider_name == "auto":
        if _is_faster_whisper_model_path(local_model):
            return FasterWhisperASR(local_model)
        return PocketSphinxASR()
    if provider_name == "pocketsphinx":
        return PocketSphinxASR()
    if provider_name == "faster_whisper":
        if not _is_faster_whisper_model_path(local_model):
            raise ASRUnavailableError(
                "Faster-Whisper requires an existing local model path; remote downloads are disabled."
            )
        return FasterWhisperASR(local_model)
    raise ASRUnavailableError("Unknown ASR provider: {}.".format(provider))
