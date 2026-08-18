# MedAssist Edge

**Offline RAG troubleshooting assistant for biomedical field engineers**

[![Python](https://img.shields.io/badge/python-3.10+-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/streamlit-1.44-red)](https://streamlit.io)
[![Ollama](https://img.shields.io/badge/llm-ollama-black)](https://ollama.ai)
[![ChromaDB](https://img.shields.io/badge/vectordb-chromadb-orange)](https://www.trychroma.com)

MedAssist Edge is a local, offline RAG system that lets field engineers query indexed device documentation for troubleshooting guidance. Everything runs on your machine via Ollama — no API keys, no cloud dependency.

> **Scope:** Technical device maintenance assistance — not patient diagnosis or autonomous repair authorization.

See [`docs/current-state.md`](docs/current-state.md) for an honest audit of what is and is not implemented.

---

## What it does today

- Index PDF, TXT, and Markdown files from `data/manuals/`
- Retrieve relevant chunks with **hybrid search** (ChromaDB vectors + BM25 keywords)
- **Evidence gate** — withholds answers when manual support is weak
- **Structured citations** with manual title, page, and source tier
- **Procedure mode** — numbered steps for warm-up, calibration, and QC questions
- Generate grounded answers with a local Ollama model
- Scope queries to a single manual or search all indexed manuals
- Log troubleshooting sessions locally
- Demo sensor anomaly detection on synthetic CSV data
- **Voice conversation:** one-button hands-free mode with auto silence detection
- **Voice output:** Kokoro TTS (or macOS system voice)
- **Retrieval eval:** golden question set + `make eval`

---

## Tech stack

| Layer | Stack |
|---|---|
| LLM | Ollama (`llama3.2:3b` by default) |
| Embeddings | Sentence Transformers (`all-MiniLM-L6-v2`) |
| Vector store | ChromaDB |
| PDF parsing | PyMuPDF |
| Frontend | Streamlit |
| Anomaly demo | scikit-learn Isolation Forest |

---

## Quick start

**Requirements:** Python 3.10+, [Ollama](https://ollama.ai) installed.

### 1. Install

```bash
cd medassist
make install
cp .env.example .env    # optional — edit models/paths if needed
ollama pull llama3.2:3b
```

### 2. Add manuals and build the index

Place PDFs or Markdown files in `data/manuals/`, then:

```bash
make ingest
```

### 3. Run the web app

Ollama usually runs as a background service on macOS. If `ollama serve` says **"address already in use"**, Ollama is already running — skip that step.

```bash
make run
```

Open **http://localhost:8501**

### Manual startup (without Make)

```bash
source .venv/bin/activate
python ingest.py --reset          # first time or after adding manuals
streamlit run app.py
```

Stop the app with **Ctrl+C**.

### Voice conversation (ChatGPT-style)

1. Click **Conversation** once
2. Speak your question — **pause when done** (auto-detects silence, no record/stop button)
3. MedAssist transcribes → answers → speaks with Kokoro
4. Automatically listens again for follow-ups
5. Click **Stop conversation** when finished

You can also type in the message box and press **Send** (spoken reply included when TTS is ready).

### Expand the corpus

```bash
make download-corpus   # WHO + IAEA public X-ray QA PDFs, archives brochures
make ingest
make eval              # retrieval hit-rate on golden questions
```

---

## Project layout

```text
app.py              Streamlit UI
query_engine.py     Ingestion, chunking, hybrid retrieval, evidence gate, Ollama prompting
hybrid_retrieval.py BM25 corpus index + reciprocal rank fusion
library_store.py    Manual registry (source_tier, retrieval_enabled) and case logs
ingest.py           CLI to rebuild the vector index
config.py           Environment-based settings
anomaly_detector.py Synthetic sensor anomaly demo
data/manuals/       Place manuals here
data/library/       Manual metadata registry
chroma_db/          Vector index (created on ingest)
```

---

## Configuration

Copy `.env.example` to `.env` to override defaults:

```bash
MEDASSIST_OLLAMA_MODEL=llama3.2:3b
MEDASSIST_EMBED_MODEL=all-MiniLM-L6-v2
MEDASSIST_RETRIEVAL_TOP_K=4
```

---

## Known limitations

- No OCR — scanned/image-only PDF pages are skipped or produce poor chunks
- No hybrid search, reranking, or evidence refusal gate yet
- Corpus quality depends entirely on what you place in `data/manuals/`
- Single-user, single-machine — JSON/JSONL storage
- Anomaly dashboard uses demo data; not connected to RAG workflow

---

## Roadmap

Phased revamp plan targets: corpus governance → structure-aware chunking → hybrid retrieval → safety gate → evaluation → FastAPI backend → voice → multimodal inputs.

Start with **Phase 1:** approved diagnostic X-ray maintenance corpus + document metadata.

See `SOURCE_GUIDE.md` for recommended public sources.

---

## Author

**Lakshya Dharwal**  
B.S.E. Biomedical Engineering, Arizona State University  
[github.com/ldharwal-asu](https://github.com/ldharwal-asu)
