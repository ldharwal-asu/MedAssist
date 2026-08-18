"""Central configuration loaded from environment variables and optional .env file."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MANUALS_DIR = ROOT_DIR / "data" / "manuals"
DEFAULT_CHROMA_DIR = ROOT_DIR / "chroma_db"
DEFAULT_LIBRARY_PATH = ROOT_DIR / "data" / "library" / "manuals.json"
DEFAULT_CASE_LOG_PATH = ROOT_DIR / "data" / "logs" / "cases.jsonl"
DEFAULT_KOKORO_DIR = ROOT_DIR / "data" / "models" / "kokoro"
DEFAULT_KOKORO_MODEL = DEFAULT_KOKORO_DIR / "kokoro-v1.0.onnx"
DEFAULT_KOKORO_VOICES = DEFAULT_KOKORO_DIR / "voices-v1.0.bin"


def _load_dotenv() -> None:
    env_path = ROOT_DIR / ".env"
    if not env_path.exists():
        return

    for line in env_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _env(key: str, default: str) -> str:
    return os.getenv(key, default)


def _env_int(key: str, default: int) -> int:
    return int(os.getenv(key, str(default)))


def _env_float(key: str, default: float) -> float:
    return float(os.getenv(key, str(default)))


_load_dotenv()


@dataclass(frozen=True)
class Settings:
    ollama_host: str
    ollama_model: str
    embed_model: str
    manuals_dir: Path
    chroma_dir: Path
    collection_name: str
    library_path: Path
    case_log_path: Path
    retrieval_top_k: int
    chunk_size: int
    chunk_overlap: int
    log_level: str
    stt_model: str
    stt_device: str
    stt_compute_type: str
    stt_language: str
    tts_rate: int
    tts_max_chars: int
    tts_backend: str
    kokoro_model_path: Path
    kokoro_voices_path: Path
    kokoro_voice: str
    kokoro_lang: str
    kokoro_speed: float
    vad_sample_rate: int
    vad_silence_seconds: float
    vad_max_seconds: float
    vad_silence_threshold: float
    hybrid_search_enabled: bool
    retrieval_candidate_k: int
    bm25_top_k: int
    evidence_max_distance: float
    evidence_min_bm25_score: float
    source_tier_boost_authoritative: float
    source_tier_boost_reference: float
    reranker_enabled: bool
    reranker_model: str
    rerank_candidate_k: int
    evidence_min_reranker_score: float


def get_settings() -> Settings:
    return Settings(
        ollama_host=_env("MEDASSIST_OLLAMA_HOST", "http://127.0.0.1:11434"),
        ollama_model=_env("MEDASSIST_OLLAMA_MODEL", "llama3.2:3b"),
        embed_model=_env("MEDASSIST_EMBED_MODEL", "all-MiniLM-L6-v2"),
        manuals_dir=Path(_env("MEDASSIST_MANUALS_DIR", str(DEFAULT_MANUALS_DIR))),
        chroma_dir=Path(_env("MEDASSIST_CHROMA_DIR", str(DEFAULT_CHROMA_DIR))),
        collection_name=_env("MEDASSIST_COLLECTION", "medassist_manuals"),
        library_path=Path(_env("MEDASSIST_LIBRARY_PATH", str(DEFAULT_LIBRARY_PATH))),
        case_log_path=Path(_env("MEDASSIST_CASE_LOG_PATH", str(DEFAULT_CASE_LOG_PATH))),
        retrieval_top_k=_env_int("MEDASSIST_RETRIEVAL_TOP_K", 4),
        chunk_size=_env_int("MEDASSIST_CHUNK_SIZE", 750),
        chunk_overlap=_env_int("MEDASSIST_CHUNK_OVERLAP", 150),
        log_level=_env("MEDASSIST_LOG_LEVEL", "INFO").upper(),
        stt_model=_env("MEDASSIST_STT_MODEL", "base"),
        stt_device=_env("MEDASSIST_STT_DEVICE", "cpu"),
        stt_compute_type=_env("MEDASSIST_STT_COMPUTE_TYPE", "int8"),
        stt_language=_env("MEDASSIST_STT_LANGUAGE", "en"),
        tts_rate=_env_int("MEDASSIST_TTS_RATE", 175),
        tts_max_chars=_env_int("MEDASSIST_TTS_MAX_CHARS", 1200),
        tts_backend=_env("MEDASSIST_TTS_BACKEND", "kokoro").lower(),
        kokoro_model_path=Path(_env("MEDASSIST_KOKORO_MODEL", str(DEFAULT_KOKORO_MODEL))),
        kokoro_voices_path=Path(_env("MEDASSIST_KOKORO_VOICES", str(DEFAULT_KOKORO_VOICES))),
        kokoro_voice=_env("MEDASSIST_KOKORO_VOICE", "af_bella"),
        kokoro_lang=_env("MEDASSIST_KOKORO_LANG", "en-us"),
        kokoro_speed=_env_float("MEDASSIST_KOKORO_SPEED", 1.0),
        vad_sample_rate=_env_int("MEDASSIST_VAD_SAMPLE_RATE", 16000),
        vad_silence_seconds=_env_float("MEDASSIST_VAD_SILENCE_SECONDS", 1.4),
        vad_max_seconds=_env_float("MEDASSIST_VAD_MAX_SECONDS", 30.0),
        vad_silence_threshold=_env_float("MEDASSIST_VAD_SILENCE_THRESHOLD", 0.012),
        hybrid_search_enabled=_env("MEDASSIST_HYBRID_SEARCH", "true").lower() in {"1", "true", "yes"},
        retrieval_candidate_k=_env_int("MEDASSIST_RETRIEVAL_CANDIDATE_K", 12),
        bm25_top_k=_env_int("MEDASSIST_BM25_TOP_K", 12),
        evidence_max_distance=_env_float("MEDASSIST_EVIDENCE_MAX_DISTANCE", 0.62),
        evidence_min_bm25_score=_env_float("MEDASSIST_EVIDENCE_MIN_BM25_SCORE", 1.5),
        source_tier_boost_authoritative=_env_float("MEDASSIST_TIER_BOOST_AUTHORITATIVE", 1.15),
        source_tier_boost_reference=_env_float("MEDASSIST_TIER_BOOST_REFERENCE", 0.85),
        reranker_enabled=_env("MEDASSIST_RERANKER_ENABLED", "true").lower() in {"1", "true", "yes"},
        reranker_model=_env(
            "MEDASSIST_RERANKER_MODEL",
            "cross-encoder/ms-marco-MiniLM-L-6-v2",
        ),
        rerank_candidate_k=_env_int("MEDASSIST_RERANK_CANDIDATE_K", 20),
        evidence_min_reranker_score=_env_float("MEDASSIST_EVIDENCE_MIN_RERANKER_SCORE", 0.0),
    )


SETTINGS = get_settings()
