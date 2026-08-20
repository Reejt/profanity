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
    source_peak = max(abs(sample) for sample in source_samples)
    if source_peak == 0:
        raise AudioValidationError("silent_audio", "Audio must contain a non-silent signal.", 422)

    mono_samples = _downmix_to_mono(source_samples, channels)
    normalized_samples = _linear_resample(mono_samples, sample_rate, TARGET_SAMPLE_RATE)
    pcm16 = _pack_pcm16(normalized_samples)
    rms_dbfs, peak_dbfs = _signal_levels(normalized_samples)
    clipping_count = sum(
        1 for sample in source_samples if abs(sample) >= CLIPPING_SAMPLE_MAGNITUDE
    )
    clipping_ratio = clipping_count / float(len(source_samples))

    return NormalizedAudio(
        pcm16=pcm16,
        sample_rate=TARGET_SAMPLE_RATE,
        channels=1,
        sample_count=len(normalized_samples),
        duration_ms=int(round(source_duration * 1000)),
        source_sample_rate=sample_rate,
        source_channels=channels,
        rms_dbfs=rms_dbfs,
        peak_dbfs=peak_dbfs,
        clipping_ratio=clipping_ratio,
        clipping_detected=clipping_count > 0,
    )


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


def _signal_levels(samples: Sequence[int]) -> tuple:
    peak = max(abs(sample) for sample in samples)
    mean_square = sum(sample * sample for sample in samples) / float(len(samples))
    rms = math.sqrt(mean_square)
    return _to_dbfs(rms), _to_dbfs(peak)


def _to_dbfs(amplitude: float) -> float:
    if amplitude <= 0:
        return MIN_DBFS
    value = 20.0 * math.log10(amplitude / 32768.0)
    return round(max(MIN_DBFS, min(0.0, value)), 3)
