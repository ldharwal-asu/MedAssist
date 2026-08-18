# MedAssist Edge — Current State Audit

Last updated: 2026-08-17

This document describes what is **actually implemented** in the repository today. It is the Phase 0 baseline for measuring future improvements.

---

## What works today

| Capability | Status | Notes |
|---|---|---|
| Text RAG over PDF/TXT/MD | ✅ | Fixed-size chunking (750 chars / 150 overlap) |
| ChromaDB vector retrieval | ✅ | Cosine similarity, top-k (default 4) |
| Ollama answer generation | ✅ | Default model: `llama3.2:3b` |
| Streamlit UI | ✅ | Troubleshoot, Manual Library, Case Log, Anomaly Dashboard |
| Manual upload + re-index | ✅ | Sidebar uploader and rebuild button |
| Per-manual search scope | ✅ | Filter retrieval by `manual_id` |
| Manual library registry | ✅ | `data/library/manuals.json` |
| Local case logging | ✅ | JSONL at `data/logs/cases.jsonl` |
| Config via env / `.env` | ✅ | `config.py` + `.env.example` |
| CLI ingest | ✅ | `python ingest.py --reset` |
| Makefile shortcuts | ✅ | `make install`, `make ingest`, `make run` |
| Basic unit tests | ✅ | `tests/test_query_engine.py` |
| Isolation Forest demo | ✅ | Synthetic sensor data only |
| Speech-to-text (STT) | ✅ | faster-whisper, browser mic via Streamlit |
| Text-to-speech (TTS) | ✅ | Kokoro ONNX (default) with macOS `say` fallback |

---

## What does not work yet

| Capability | Status |
|---|---|
| Voice (STT/TTS) | ✅ | faster-whisper STT + macOS `say` TTS |
| OCR for scanned PDFs | ❌ Image-heavy pages produce empty chunks |
| Hybrid search (BM25) | ❌ Vector-only retrieval |
| Reranking | ❌ Not implemented |
| Evidence-quality / distance gate | ❌ Weak matches still sent to LLM |
| Structured JSON answer schema | ❌ Free-form LLM text only |
| Brochure exclusion / source authority | ❌ No `retrieval_enabled` flag |
| Evaluation dataset / metrics | ❌ Not implemented |
| FastAPI backend | ❌ Streamlit calls engine directly |
| Telemetry → RAG workflow | ❌ Anomaly tab is standalone |
| Conversation history in LLM | ❌ Not passed to Ollama |
| LangChain | ❌ Not used |
| Corpus download scripts | ❌ `scripts/` folder does not exist |

---

## Current corpus

Files physically present in `data/manuals/`:

- `FDA_Device_Event_Data_Official_Sources.md`
- `Siemens_XRay_Official_Source_Notes.md`

These are **reference notes**, not full service manuals. For meaningful troubleshooting demos, add PDFs such as the WHO X-Ray Maintenance Workbook (see `SOURCE_GUIDE.md`).

---

## Architecture (actual)

```text
User question (Streamlit)
    → query_engine.MedAssistEngine
        → Sentence Transformers embeddings (all-MiniLM-L6-v2)
        → ChromaDB retrieval (top-k)
        → Ollama chat (llama3.2:3b)
    → Answer + source list + case log entry
```

---

## Configuration

All settings are loaded from environment variables (see `.env.example`):

| Variable | Default |
|---|---|
| `MEDASSIST_OLLAMA_HOST` | `http://127.0.0.1:11434` |
| `MEDASSIST_OLLAMA_MODEL` | `llama3.2:3b` |
| `MEDASSIST_EMBED_MODEL` | `all-MiniLM-L6-v2` |
| `MEDASSIST_RETRIEVAL_TOP_K` | `4` |
| `MEDASSIST_CHUNK_SIZE` | `750` |
| `MEDASSIST_CHUNK_OVERLAP` | `150` |

---

## Next recommended phase

**Phase 1:** Build an approved diagnostic X-ray maintenance corpus, add document metadata/versioning, exclude noisy sources, then rebuild the index.
