"""In-memory validation and normalization for accepted WAV audio."""

from __future__ import annotations

from array import array
from dataclasses import dataclass
import math
import struct
import sys
from typing import List, Sequence


MAX_AUDIO_BYTES = 10 * 1024 * 1024
MIN_DURATION_SECONDS = 0.25
MAX_DURATION_SECONDS = 120.0
MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 48000
TARGET_SAMPLE_RATE = 16000
PCM16_SAMPLE_WIDTH = 2
CLIPPING_SAMPLE_MAGNITUDE = 32760
CLIPPING_RATIO_THRESHOLD = 0.01
MIN_DBFS = -120.0


class AudioValidationError(ValueError):
    """A client-safe audio validation failure with HTTP mapping intent."""

    def __init__(self, code: str, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.code = code
        self.status_code = status_code
        self.message = message


@dataclass(frozen=True)
class NormalizedAudio:
    """16 kHz mono PCM16 derived wholly in memory from an accepted WAV."""

    pcm16: bytes
    sample_rate: int
    channels: int
    sample_count: int
    duration_ms: int
    source_sample_rate: int
    source_channels: int
    rms_dbfs: float
    peak_dbfs: float
    clipping_ratio: float
    clipping_detected: bool


@dataclass(frozen=True)
class ProsodyEvidence:
    """Signal measurements for one normalized transcript time window.

    Clipping is elevated only when at least one percent of samples in the
    window are at (or effectively at) PCM16 full scale.  This keeps an
    isolated clipped sample from changing an incident score.
    """

    rms_dbfs: float
    peak_dbfs: float
    clipping_ratio: float
    clipping_detected: bool


def decode_wav(raw_audio: bytes) -> NormalizedAudio:
    """Validate a PCM16 RIFF/WAVE byte stream and normalize it to 16 kHz mono.

    The caller deliberately supplies bytes rather than a filename or MIME value, so
    media-type claims cannot influence acceptance.  This function never writes to
    disk and retains only in-memory PCM during conversion.
    """
    raw = _coerce_audio_bytes(raw_audio)
    if len(raw) > MAX_AUDIO_BYTES:
        raise AudioValidationError(
            "audio_too_large", "Audio exceeds the 10 MiB upload limit.", 413
        )

    format_info, data_chunks = _parse_riff_wave(raw)
    audio_format, channels, sample_rate, byte_rate, block_align, bits_per_sample = format_info

    if audio_format != 1:
        raise AudioValidationError(
            "unsupported_audio_format", "Only uncompressed PCM WAV audio is supported.", 415
        )
    if bits_per_sample != 16:
        raise AudioValidationError(
            "unsupported_audio_format", "Only 16-bit PCM WAV audio is supported.", 415
        )
    if channels not in (1, 2):
        raise AudioValidationError(
            "unsupported_audio_format", "Only mono or stereo WAV audio is supported.", 415
        )
    if not MIN_SAMPLE_RATE <= sample_rate <= MAX_SAMPLE_RATE:
        raise AudioValidationError(
            "unsupported_audio_format", "WAV sample rate must be between 8 kHz and 48 kHz.", 415
        )

    expected_block_align = channels * PCM16_SAMPLE_WIDTH
    if block_align != expected_block_align or byte_rate != sample_rate * block_align:
        raise AudioValidationError(
            "malformed_wav", "WAV format fields are internally inconsistent.", 400
        )

    pcm_source = b"".join(data_chunks)
    if not pcm_source or len(pcm_source) % block_align:
        raise AudioValidationError("malformed_wav", "WAV PCM data is truncated or invalid.", 400)

    source_frame_count = len(pcm_source) // block_align
    source_duration = source_frame_count / float(sample_rate)
    if not MIN_DURATION_SECONDS <= source_duration <= MAX_DURATION_SECONDS:
        raise AudioValidationError(
            "invalid_audio_duration", "Audio duration must be between 0.25 and 120 seconds.", 422
        )

    source_samples = _pcm16_samples(pcm_source)
    mono_samples = _downmix_to_mono(source_samples, channels)
    normalized_samples = _linear_resample(mono_samples, sample_rate, TARGET_SAMPLE_RATE)
    evidence = _prosody_evidence(normalized_samples)
    if evidence.peak_dbfs == MIN_DBFS:
        raise AudioValidationError("silent_audio", "Audio must contain a non-silent signal.", 422)
    pcm16 = _pack_pcm16(normalized_samples)

    return NormalizedAudio(
        pcm16=pcm16,
        sample_rate=TARGET_SAMPLE_RATE,
        channels=1,
        sample_count=len(normalized_samples),
        duration_ms=int(round(source_duration * 1000)),
        source_sample_rate=sample_rate,
        source_channels=channels,
        rms_dbfs=evidence.rms_dbfs,
        peak_dbfs=evidence.peak_dbfs,
        clipping_ratio=evidence.clipping_ratio,
        clipping_detected=evidence.clipping_detected,
    )


def segment_prosody(audio: NormalizedAudio, start_ms: int, end_ms: int) -> ProsodyEvidence:
    """Measure the normalized PCM window associated with one transcript segment."""
    bounded_start = max(0, min(int(start_ms), audio.duration_ms))
    bounded_end = max(bounded_start, min(int(end_ms), audio.duration_ms))
    start_sample = min(audio.sample_count, bounded_start * audio.sample_rate // 1000)
    end_sample = min(
        audio.sample_count,
        int(math.ceil(bounded_end * audio.sample_rate / 1000.0)),
    )
    if end_sample <= start_sample:
        return ProsodyEvidence(MIN_DBFS, MIN_DBFS, 0.0, False)
    samples = _pcm16_samples(
        audio.pcm16[start_sample * PCM16_SAMPLE_WIDTH : end_sample * PCM16_SAMPLE_WIDTH]
    )
    return _prosody_evidence(samples)


def _coerce_audio_bytes(raw_audio: bytes) -> bytes:
    if not isinstance(raw_audio, (bytes, bytearray, memoryview)):
        raise AudioValidationError("malformed_wav", "Audio upload must contain binary WAV data.", 400)
    return bytes(raw_audio)


def _parse_riff_wave(raw: bytes) -> tuple:
    if len(raw) < 12 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise AudioValidationError("malformed_wav", "Audio is not a RIFF/WAVE file.", 400)

    declared_size = struct.unpack_from("<I", raw, 4)[0]
    container_end = declared_size + 8
    if container_end < 12 or container_end > len(raw):
        raise AudioValidationError("malformed_wav", "WAV header declares truncated content.", 400)

    offset = 12
    fmt_chunk = None
    data_chunks: List[bytes] = []
    while offset < container_end:
        if offset + 8 > container_end:
            raise AudioValidationError("malformed_wav", "WAV chunk header is truncated.", 400)
        chunk_id = raw[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", raw, offset + 4)[0]
        payload_start = offset + 8
        payload_end = payload_start + chunk_size
        padded_end = payload_end + (chunk_size & 1)
        if payload_end > container_end or padded_end > container_end:
            raise AudioValidationError("malformed_wav", "WAV chunk data is truncated.", 400)
        if chunk_id == b"fmt ":
            if fmt_chunk is not None:
                raise AudioValidationError("malformed_wav", "WAV contains multiple format chunks.", 400)
            fmt_chunk = raw[payload_start:payload_end]
        elif chunk_id == b"data":
            data_chunks.append(raw[payload_start:payload_end])
        offset = padded_end

    if offset != container_end or fmt_chunk is None or not data_chunks:
        raise AudioValidationError("malformed_wav", "WAV is missing required format or data chunks.", 400)
    if len(fmt_chunk) < 16:
        raise AudioValidationError("malformed_wav", "WAV format chunk is truncated.", 400)
    return struct.unpack_from("<HHIIHH", fmt_chunk), data_chunks


def _pcm16_samples(payload: bytes) -> array:
    samples = array("h")
    samples.frombytes(payload)
    if sys.byteorder != "little":
        samples.byteswap()
    return samples


def _downmix_to_mono(samples: Sequence[int], channels: int) -> array:
    if channels == 1:
        return array("h", samples)

    mono = array("h")
    for offset in range(0, len(samples), 2):
        total = samples[offset] + samples[offset + 1]
        mono.append(total // 2 if total >= 0 else -((-total) // 2))
    return mono


def _linear_resample(samples: Sequence[int], source_rate: int, target_rate: int) -> array:
    if source_rate == target_rate:
        return array("h", samples)

    target_count = max(1, int(round(len(samples) * target_rate / float(source_rate))))
    result = array("h")
    last_index = len(samples) - 1
    for target_index in range(target_count):
        source_position = target_index * source_rate / float(target_rate)
        left_index = min(int(source_position), last_index)
        right_index = min(left_index + 1, last_index)
        fraction = source_position - left_index
        interpolated = samples[left_index] + (samples[right_index] - samples[left_index]) * fraction
        result.append(max(-32768, min(32767, int(round(interpolated)))))
    return result


def _pack_pcm16(samples: array) -> bytes:
    packed = array("h", samples)
    if sys.byteorder != "little":
        packed.byteswap()
    return packed.tobytes()


def _prosody_evidence(samples: Sequence[int]) -> ProsodyEvidence:
    if not samples:
        return ProsodyEvidence(MIN_DBFS, MIN_DBFS, 0.0, False)
    peak = 0
    square_sum = 0
    clipping_count = 0
    for sample in samples:
        magnitude = abs(sample)
        peak = max(peak, magnitude)
        square_sum += sample * sample
        if magnitude >= CLIPPING_SAMPLE_MAGNITUDE:
            clipping_count += 1
    rms = math.sqrt(square_sum / float(len(samples)))
    clipping_ratio = clipping_count / float(len(samples))
    return ProsodyEvidence(
        rms_dbfs=_to_dbfs(rms),
        peak_dbfs=_to_dbfs(peak),
        clipping_ratio=clipping_ratio,
        clipping_detected=clipping_ratio >= CLIPPING_RATIO_THRESHOLD,
    )


def _to_dbfs(amplitude: float) -> float:
    if amplitude <= 0:
        return MIN_DBFS
    value = 20.0 * math.log10(amplitude / 32768.0)
    return round(max(MIN_DBFS, min(0.0, value)), 3)
