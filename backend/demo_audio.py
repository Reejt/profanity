"""Decode the extension and meeting bot inputs for the existing WAV analyzer."""

from __future__ import annotations

from io import BytesIO
from typing import BinaryIO, Iterator
import wave

from .audio import MIN_DURATION_SECONDS, PCM16_SAMPLE_WIDTH, TARGET_SAMPLE_RATE
from .service import AnalysisError


MAX_DEMO_AUDIO_BYTES = 2 * 1024 * 1024
MAX_DEMO_SECONDS = 30
MEETING_WINDOW_SECONDS = 60
PCM_BYTES_PER_SECOND = TARGET_SAMPLE_RATE * PCM16_SAMPLE_WIDTH
DEMO_AUDIO_SOURCES = {
    "chrome_tab": ("webm", "Chrome extension"),
    "meet_bot": ("mp3", "Google Meet bot"),
    "meet_replay": ("mp3", "Google Meet bot · Replay"),
}


def demo_audio_to_wav(payload: bytes, container_format: str) -> bytes:
    if len(payload) > MAX_DEMO_AUDIO_BYTES:
        raise AnalysisError("demo_audio_too_large", "Demo audio must be no larger than 2 MiB.", 413)
    pcm = bytearray()
    for frame in pcm_frames(BytesIO(payload), container_format):
        if len(pcm) + len(frame) > MAX_DEMO_SECONDS * PCM_BYTES_PER_SECOND:
            raise AnalysisError("demo_audio_too_long", "Demo recordings must be 30 seconds or shorter.", 422)
        pcm.extend(frame)
    return encode_wav(pcm)


def meeting_audio_windows(recording: BinaryIO) -> Iterator[tuple[int, int, bytes]]:
    window_bytes = MEETING_WINDOW_SECONDS * PCM_BYTES_PER_SECOND
    minimum_bytes = int(MIN_DURATION_SECONDS * PCM_BYTES_PER_SECOND)
    offset_ms = 0
    pcm = bytearray()
    for frame in pcm_frames(recording, "mp3"):
        pcm.extend(frame)
        # Leave a small tail with its preceding window if it cannot be analyzed on its own.
        while len(pcm) >= window_bytes + minimum_bytes:
            yield offset_ms, MEETING_WINDOW_SECONDS * 1000, encode_wav(pcm[:window_bytes])
            del pcm[:window_bytes]
            offset_ms += MEETING_WINDOW_SECONDS * 1000
    if pcm:
        duration_ms = round(len(pcm) * 1000 / PCM_BYTES_PER_SECOND)
        yield offset_ms, duration_ms, encode_wav(pcm)
    elif not offset_ms:
        raise AnalysisError("invalid_demo_audio", "The recording did not contain any decodable audio.")


def pcm_frames(recording: BinaryIO, container_format: str) -> Iterator[bytes]:
    try:
        import av
    except ImportError as error:
        raise AnalysisError("demo_decoder_unavailable", "Install the project dependencies to decode demo audio.", 503) from error

    allowed_codecs = {"webm": {"opus"}, "mp3": {"mp3", "mp3float"}}

    def pcm_bytes(frame):
        # Slice away PyAV's plane padding.
        return bytes(frame.planes[0])[:frame.samples * PCM16_SAMPLE_WIDTH]

    try:
        with av.open(recording, format=container_format, mode="r") as container:
            audio = container.streams.audio
            if len(audio) != 1 or container.streams.video or audio[0].codec_context.name not in allowed_codecs[container_format]:
                raise ValueError("Expected one audio stream in the selected format")
            resampler = av.AudioResampler(format="s16", layout="mono", rate=TARGET_SAMPLE_RATE)
            for frame in container.decode(audio=0):
                yield from map(pcm_bytes, resampler.resample(frame))
            yield from map(pcm_bytes, resampler.resample(None))
    except (av.FFmpegError, ValueError, OSError) as error:
        raise AnalysisError("invalid_demo_audio", "The capture could not be decoded as demo audio.", 422) from error


def encode_wav(pcm: bytes | bytearray) -> bytes:
    wav = BytesIO()
    with wave.open(wav, "wb") as output:
        output.setparams((1, 2, TARGET_SAMPLE_RATE, 0, "NONE", "not compressed"))
        output.writeframes(pcm)
    return wav.getvalue()
