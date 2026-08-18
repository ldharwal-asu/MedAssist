"""Capture microphone audio locally with silence detection (hands-free stop)."""

from __future__ import annotations

import io
import time
import wave
from dataclasses import dataclass

import numpy as np

from config import SETTINGS
from medassist_logging import get_logger

logger = get_logger("voice_capture")


@dataclass(frozen=True)
class CaptureResult:
    audio_bytes: bytes
    duration_seconds: float
    sample_rate: int


def local_microphone_available() -> bool:
    try:
        import sounddevice as sd  # noqa: F401

        devices = sd.query_devices()
        return any(device.get("max_input_channels", 0) > 0 for device in devices)
    except Exception:
        return False


def _rms(chunk: np.ndarray) -> float:
    if chunk.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(chunk))))


def _to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())
    return buffer.getvalue()


def record_until_silence(
    sample_rate: int | None = None,
    silence_seconds: float | None = None,
    max_seconds: float | None = None,
    silence_threshold: float | None = None,
    block_duration: float = 0.1,
) -> CaptureResult:
    import sounddevice as sd

    sample_rate = sample_rate or SETTINGS.vad_sample_rate
    silence_seconds = silence_seconds or SETTINGS.vad_silence_seconds
    max_seconds = max_seconds or SETTINGS.vad_max_seconds
    silence_threshold = silence_threshold or SETTINGS.vad_silence_threshold

    frames: list[np.ndarray] = []
    started_at = time.time()
    speech_started = False
    silent_blocks = 0
    blocks_for_silence = max(1, int(silence_seconds / block_duration))
    block_size = int(sample_rate * block_duration)

    logger.info(
        "capture_started sample_rate=%s silence_seconds=%s max_seconds=%s",
        sample_rate,
        silence_seconds,
        max_seconds,
    )

    with sd.InputStream(samplerate=sample_rate, channels=1, dtype="float32") as stream:
        while True:
            chunk, _overflowed = stream.read(block_size)
            chunk = chunk.reshape(-1)
            frames.append(chunk.copy())

            level = _rms(chunk)
            if level >= silence_threshold:
                speech_started = True
                silent_blocks = 0
            elif speech_started:
                silent_blocks += 1

            elapsed = time.time() - started_at
            if speech_started and silent_blocks >= blocks_for_silence:
                break
            if elapsed >= max_seconds:
                break

    if not frames:
        raise RuntimeError("No audio captured from the microphone.")

    samples = np.concatenate(frames)
    if not speech_started:
        raise RuntimeError(
            "No speech detected. Move closer to the microphone and try again."
        )

    duration = len(samples) / sample_rate
    wav_bytes = _to_wav_bytes(samples, sample_rate)
    logger.info("capture_completed duration_seconds=%.2f bytes=%s", duration, len(wav_bytes))
    return CaptureResult(
        audio_bytes=wav_bytes,
        duration_seconds=duration,
        sample_rate=sample_rate,
    )
