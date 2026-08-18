"""Local speech-to-text and text-to-speech for MedAssist Edge."""

from __future__ import annotations

import re
import shutil
import subprocess
import tempfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from config import SETTINGS
from medassist_logging import get_logger

logger = get_logger("voice")

KOKORO_MODEL_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/kokoro-v1.0.onnx"
)
KOKORO_VOICES_URL = (
    "https://github.com/thewh1teagle/kokoro-onnx/releases/download/"
    "model-files-v1.0/voices-v1.0.bin"
)

DIGIT_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

SPOKEN_NUMBER_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "10": "ten",
    "11": "eleven",
    "12": "twelve",
    "13": "thirteen",
    "14": "fourteen",
    "15": "fifteen",
    "16": "sixteen",
    "17": "seventeen",
    "18": "eighteen",
    "19": "nineteen",
    "20": "twenty",
    "30": "thirty",
    "40": "forty",
    "50": "fifty",
    "60": "sixty",
    "70": "seventy",
    "80": "eighty",
    "90": "ninety",
}


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    raw_text: str
    language: str | None
    duration_seconds: float


@dataclass(frozen=True)
class SpokenAnswer:
    audio_path: Path
    spoken_text: str
    backend: str
    duration_seconds: float


_kokoro_engine = None
_whisper_model = None


def _kokoro_models_present() -> bool:
    return SETTINGS.kokoro_model_path.exists() and SETTINGS.kokoro_voices_path.exists()


def _kokoro_importable() -> bool:
    try:
        import kokoro_onnx  # noqa: F401

        return True
    except ImportError:
        return False


def _system_tts_available() -> bool:
    if shutil.which("say") and shutil.which("afconvert"):
        return True
    try:
        import pyttsx3  # noqa: F401

        return True
    except ImportError:
        return False


def voice_dependencies_available() -> dict[str, bool | str]:
    stt_ready = False
    try:
        import faster_whisper  # noqa: F401

        stt_ready = True
    except ImportError:
        pass

    kokoro_ready = _kokoro_importable() and _kokoro_models_present()
    system_ready = _system_tts_available()
    backend = SETTINGS.tts_backend

    tts_ready = False
    tts_engine = "unavailable"
    if backend == "kokoro" and kokoro_ready:
        tts_ready = True
        tts_engine = "kokoro"
    elif backend == "system" and system_ready:
        tts_ready = True
        tts_engine = "system"
    elif backend == "auto":
        if kokoro_ready:
            tts_ready = True
            tts_engine = "kokoro"
        elif system_ready:
            tts_ready = True
            tts_engine = "system"

    return {
        "stt": stt_ready,
        "tts": tts_ready,
        "tts_engine": tts_engine,
        "kokoro_installed": _kokoro_importable(),
        "kokoro_models": _kokoro_models_present(),
        "system_tts": system_ready,
        "ffmpeg": shutil.which("ffmpeg") is not None,
    }


def refresh_voice_status() -> dict[str, bool | str]:
    return voice_dependencies_available()


def download_kokoro_models(
    model_path: Path = SETTINGS.kokoro_model_path,
    voices_path: Path = SETTINGS.kokoro_voices_path,
) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    if not model_path.exists():
        logger.info("Downloading Kokoro model to %s", model_path)
        urllib.request.urlretrieve(KOKORO_MODEL_URL, model_path)
    if not voices_path.exists():
        logger.info("Downloading Kokoro voices to %s", voices_path)
        urllib.request.urlretrieve(KOKORO_VOICES_URL, voices_path)


def normalize_stt_transcript(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(r"\bE\s+(\d+)\b", r"E-\1", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bE(\d+)\b", r"E-\1", cleaned, flags=re.IGNORECASE)
    return cleaned


def _number_to_words(number: str) -> str:
    if number in SPOKEN_NUMBER_WORDS:
        return SPOKEN_NUMBER_WORDS[number]

    value = int(number)
    if value < 100:
        tens, ones = divmod(value, 10)
        if ones == 0:
            return SPOKEN_NUMBER_WORDS[str(tens * 10)]
        return f"{SPOKEN_NUMBER_WORDS[str(tens * 10)]} {SPOKEN_NUMBER_WORDS[str(ones)]}"

    return " ".join(DIGIT_WORDS[digit] for digit in number)


def normalize_for_tts(text: str, max_chars: int | None = None) -> str:
    limit = max_chars or SETTINGS.tts_max_chars
    spoken = text.strip()
    spoken = re.sub(
        r"\bE-(\d+)\b",
        lambda match: f"E {_number_to_words(match.group(1))}",
        spoken,
        flags=re.IGNORECASE,
    )
    spoken = spoken.replace("kV", "kilovolts")
    spoken = spoken.replace("mA", "milliamps")
    spoken = spoken.replace("°C", " degrees Celsius")
    spoken = re.sub(r"\b(\d+)\s*V\b", r"\1 volts", spoken)
    spoken = re.sub(r"\s+", " ", spoken).strip()
    if len(spoken) > limit:
        spoken = spoken[: limit - 3].rsplit(" ", 1)[0] + "..."
    return spoken


def _write_temp_audio(audio_bytes: bytes, suffix: str) -> Path:
    temp_file = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    temp_file.write(audio_bytes)
    temp_file.flush()
    temp_file.close()
    return Path(temp_file.name)


def _get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel

        _whisper_model = WhisperModel(
            SETTINGS.stt_model,
            device=SETTINGS.stt_device,
            compute_type=SETTINGS.stt_compute_type,
        )
    return _whisper_model


def transcribe_audio(audio_bytes: bytes, suffix: str = ".wav") -> TranscriptionResult:
    try:
        from faster_whisper import WhisperModel  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Speech-to-text is not installed. Run: pip install faster-whisper"
        ) from exc

    started_at = perf_counter()
    audio_path = _write_temp_audio(audio_bytes, suffix)
    try:
        model = _get_whisper_model()
        segments, info = model.transcribe(
            str(audio_path),
            beam_size=5,
            language=SETTINGS.stt_language or None,
            vad_filter=True,
        )
        raw_text = " ".join(segment.text.strip() for segment in segments).strip()
        if not raw_text:
            raise RuntimeError(
                "No speech detected. Try speaking closer to the microphone for 2–3 seconds."
            )

        normalized = normalize_stt_transcript(raw_text)
        duration = perf_counter() - started_at
        logger.info(
            "stt_completed duration_seconds=%.2f chars=%s language=%s",
            duration,
            len(normalized),
            info.language,
        )
        return TranscriptionResult(
            text=normalized,
            raw_text=raw_text,
            language=info.language,
            duration_seconds=duration,
        )
    finally:
        audio_path.unlink(missing_ok=True)


def _get_kokoro_engine():
    global _kokoro_engine
    if _kokoro_engine is None:
        from kokoro_onnx import Kokoro

        if not _kokoro_models_present():
            download_kokoro_models()
        _kokoro_engine = Kokoro(
            str(SETTINGS.kokoro_model_path),
            str(SETTINGS.kokoro_voices_path),
        )
    return _kokoro_engine


def _synthesize_with_kokoro(text: str, output_path: Path) -> Path:
    import soundfile as sf

    engine = _get_kokoro_engine()
    available_voices = engine.get_voices()
    voice = SETTINGS.kokoro_voice
    if voice not in available_voices:
        voice = "af_bella" if "af_bella" in available_voices else available_voices[0]

    speed = max(0.5, min(SETTINGS.kokoro_speed, 2.0))
    audio, sample_rate = engine.create(
        text,
        voice=voice,
        speed=speed,
        lang=SETTINGS.kokoro_lang,
    )
    sf.write(output_path, audio, sample_rate)
    return output_path


def _synthesize_with_macos(text: str, output_path: Path) -> Path:
    aiff_path = output_path.with_suffix(".aiff")
    subprocess.run(
        ["say", "-r", str(SETTINGS.tts_rate), "-o", str(aiff_path), text],
        check=True,
    )
    subprocess.run(
        ["afconvert", "-f", "WAVE", "-d", "LEI16", str(aiff_path), str(output_path)],
        check=True,
    )
    aiff_path.unlink(missing_ok=True)
    return output_path


def _synthesize_with_pyttsx3(text: str, output_path: Path) -> Path:
    import pyttsx3

    engine = pyttsx3.init()
    engine.setProperty("rate", SETTINGS.tts_rate)
    engine.save_to_file(text, str(output_path))
    engine.runAndWait()
    return output_path


def _resolve_tts_backend() -> str:
    backend = SETTINGS.tts_backend
    if backend == "auto":
        if _kokoro_importable() and _kokoro_models_present():
            return "kokoro"
        if _system_tts_available():
            return "system"
        raise RuntimeError("No TTS backend available.")
    if backend == "kokoro":
        if not _kokoro_importable():
            raise RuntimeError(
                "Kokoro TTS is not installed. Run: pip install kokoro-onnx soundfile"
            )
        if not _kokoro_models_present():
            download_kokoro_models()
        return "kokoro"
    if backend == "system":
        if not _system_tts_available():
            raise RuntimeError("System TTS is not available on this machine.")
        return "system"
    raise RuntimeError(f"Unknown TTS backend: {backend}")


def synthesize_speech(text: str) -> tuple[Path, str, str]:
    spoken_text = normalize_for_tts(text)
    if not spoken_text:
        raise RuntimeError("Nothing to speak.")

    output_path = Path(tempfile.NamedTemporaryFile(suffix=".wav", delete=False).name)
    started_at = perf_counter()
    backend = _resolve_tts_backend()

    if backend == "kokoro":
        _synthesize_with_kokoro(spoken_text, output_path)
    elif shutil.which("say") and shutil.which("afconvert"):
        _synthesize_with_macos(spoken_text, output_path)
    else:
        _synthesize_with_pyttsx3(spoken_text, output_path)

    logger.info(
        "tts_completed backend=%s duration_seconds=%.2f spoken_chars=%s",
        backend,
        perf_counter() - started_at,
        len(spoken_text),
    )
    return output_path, spoken_text, backend


def summarize_for_speech(answer: str) -> str:
    lines = [line.strip() for line in answer.splitlines() if line.strip()]
    if not lines:
        return answer
    summary_lines = lines[:6]
    return " ".join(summary_lines)


def speak_answer(answer: str) -> SpokenAnswer:
    started_at = perf_counter()
    speech_text = summarize_for_speech(answer)
    audio_path, spoken_text, backend = synthesize_speech(speech_text)
    return SpokenAnswer(
        audio_path=audio_path,
        spoken_text=spoken_text,
        backend=backend,
        duration_seconds=perf_counter() - started_at,
    )


def play_audio_file(audio_path: Path) -> None:
    """Play a WAV file locally so conversation mode can finish speaking before re-listening."""
    if shutil.which("afplay"):
        subprocess.run(["afplay", str(audio_path)], check=False)
        return
    if shutil.which("ffplay"):
        subprocess.run(
            ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(audio_path)],
            check=False,
        )


def speak_status_message(message: str) -> None:
    """Short spoken status cue during voice conversation (e.g. before retrieval)."""
    try:
        if not voice_dependencies_available()["tts"]:
            return
        audio_path, _, _ = synthesize_speech(message[:180])
        play_audio_file(audio_path)
    except Exception as exc:
        logger.warning("status_speech_failed error=%s", exc)
