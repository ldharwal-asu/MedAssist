# MedAssist Edge

**Offline RAG-based diagnostic assistant for medical device field maintenance**

[![Python](https://img.shields.io/badge/python-3.10+-blue)](https://python.org)
[![Streamlit](https://img.shields.io/badge/streamlit-1.x-red)](https://streamlit.io)
[![Ollama](https://img.shields.io/badge/llm-ollama-black)](https://ollama.ai)
[![ChromaDB](https://img.shields.io/badge/vectordb-chromadb-orange)](https://www.trychroma.com)

MedAssist Edge is a local, offline RAG (Retrieval-Augmented Generation) system that lets biomedical engineers query a curated library of device service manuals, FDA failure reports, and international QA standards to troubleshoot medical imaging equipment — without an internet connection or cloud dependency.

---

## What it does

A field engineer types a fault description ("Siemens X-ray shows error E-47, no image output") and the system retrieves relevant chunks from indexed technical documentation, then generates a structured diagnostic response with cited sources. Everything runs locally via Ollama — no API keys, no data leaves the machine.

---

## Tech Stack

| Layer | Stack |
|---|---|
| LLM | Ollama (local inference, llama3 / mistral) |
| RAG orchestration | LangChain |
| Vector store | ChromaDB |
| Embeddings | HuggingFace sentence-transformers |
| Frontend | Streamlit |
| Anomaly detection | scikit-learn (Isolation Forest) |
| Corpus scripts | Python 3, openFDA API |

---

## Architecture

```
User query
    ↓
query_engine.py — chunk retrieval (n=8, distance threshold 0.85)
    ↓
Ollama LLM — structured answer generation
    ↓
Streamlit UI — DIAGNOSIS / STEPS / EVIDENCE / GAPS format
```

**Core modules:**

- `app.py` — Streamlit frontend with persistent chat history, per-document RAG toggles, and anomaly dashboard
- `query_engine.py` — document ingestion, chunking (1000 chars / 200 overlap), embedding, retrieval, and LLM prompting
- `library_store.py` — document registry with auto-classification (brochure / service reference / regulatory) and include-in-RAG flags per document
- `anomaly_detector.py` — Isolation Forest pipeline for sensor stream anomaly detection with precision/recall reporting

---

## Corpus

The knowledge base was rebuilt from scratch after the initial prototype was found to contain 6 of 8 sources with zero troubleshooting value (marketing brochures, a press release, and the project's own spec doc indexed as a "manual"). The current corpus contains verified, legitimate sources:

| Source | Type | Content |
|---|---|---|
| WHO Medical Equipment Maintenance Programme Overview | Service reference | Maintenance procedures, fault patterns |
| WHO X-Ray Equipment Maintenance and Repairs Workbook | Service reference | 272 pages of real repair guidance |
| IAEA Human Health Series No. 39 — Remote and Automated QC for Radiography | QA reference | QC protocols, automated testing |
| IAEA Human Health Series No. 47 — Handbook of Basic QC Tests for Diagnostic Radiology | QA reference | Acceptance testing, QC test procedures |
| IAEA Safety Reports Series No. 39 — Applying Radiation Safety Standards in Diagnostic Radiology | Regulatory | Safety standards, fault reporting |
| AAPM Report No. 116 (TG-116) — Exposure Indicator for Digital Radiography | QA reference | Digital radiography QA |
| AAPM Task Group 150 — Acceptance Testing and QC of Digital Radiographic Imaging Systems | QA reference | Acceptance testing protocols |
| UK HSE PM77 — Equipment Used in Connection with Medical Exposure | Regulatory | Equipment compliance guidance |
| NHS HBN 6 — Facilities for Diagnostic Imaging and Interventional Radiology | Regulatory | Facility and equipment standards |
| FDA MAUDE database (openFDA API) | Real-world failure data | Actual device malfunction reports by manufacturer and model |

The FDA MAUDE data is pulled programmatically via `scripts/fetch_fda_events.py` for X-ray device product codes: IYO (conventional DR), KZH (digital DR), LLX (computed radiography), KZG (fluoroscopy), IYN (mobile X-ray).

**Estimated corpus size after full ingestion: ~3,000–5,000 chunks** (up from ~1,486 chunks, mostly marketing content, in the initial version).

---

## QA Features

### Document source classification

`library_store.py` auto-classifies each document on ingest using filename token matching:

- `brochure` — marketing PDFs, product stories
- `service_reference` — maintenance workbooks, repair guides
- `reference` — regulatory and standards documents

Documents classified as `brochure` are excluded from RAG retrieval by default and trigger a warning banner in the UI.

### Per-document RAG toggle

Each document in the Manual Library tab has an include-in-RAG toggle. Toggling off a source excludes it from retrieval without deleting the file. This was built specifically to handle cases where a document is useful to have on record but should not influence answers (e.g. a product brochure with no fault data).

### Distance threshold filtering

Results with cosine distance above 0.85 are dropped before LLM generation rather than passed as low-confidence noise. This reduces hallucination on queries where the corpus has no relevant content.

### Structured answer format

Every response is forced into: `DIAGNOSIS / SUPPORTED STEPS / EVIDENCE / GAPS`. The GAPS field explicitly surfaces what the system does not know — which is more useful than a confident wrong answer.

### Conversation history

The last 3 exchanges are passed as context on every query. Follow-up questions ("what about error E-49?") work correctly.

### Image-heavy page detection

Pages with fewer than 80 characters of extracted text are flagged as likely image-only during ingestion and excluded from the index, with a warning surfaced to the user. Prevents empty chunks from polluting retrieval.

---

## Anomaly Detection

The `anomaly_detector.py` module runs Isolation Forest on simulated device sensor streams. Key design decisions:

- Injection windows are randomised using a separate RNG stream from the data generation seed — the detector has no access to injection locations, making detection genuine rather than staged
- `detection_summary()` returns precision, recall, TP/FP/FN against ground truth
- Contamination rate is configurable via UI slider (0.01–0.20), not hardcoded
- Ground-truth injection points and model detections are overlaid on the same chart

**Validated result:** 100% precision, 56% recall at 5% contamination with randomised injection windows.

---

## Known Limitations

- Proprietary Siemens/GE/Philips service manuals are not included — they require manufacturer portal access. The corpus covers QA protocols and FDA failure reports but not device-specific error code tables.
- Ollama must be running locally before launch. No cloud fallback.
- Single-user, single-machine architecture. JSON/JSONL persistence does not support concurrent users.
- No OCR pipeline — image-only PDFs (scanned pages, diagrams) produce empty chunks and are excluded from the index.

---

## Setup

**Requirements:** Python 3.10+, Ollama installed and running locally.

```bash
# Install dependencies
pip install -r requirements.txt

# Pull a model via Ollama (one-time)
ollama pull llama3

# Build the corpus
python3 scripts/exclude_brochures.py       # exclude low-value sources
python3 scripts/download_public_docs.py    # download 9 verified public PDFs
python3 scripts/fetch_fda_events.py        # pull FDA MAUDE failure reports
python3 ingest.py --reset                  # build the vector index

# Run
ollama serve                               # terminal 1
streamlit run app.py                       # terminal 2
```

App runs at `http://localhost:8501`.

---

## Project Background

Built as part of an independent biomedical engineering project to explore practical RAG system design, document quality control, and offline LLM deployment for resource-constrained clinical environments. The initial prototype was audited, found to have a critically poor knowledge base, and rebuilt from scratch — including automated corpus quality scripts and document source classification to prevent the same failure mode from recurring.

---

## Author

**Lakshya Dharwal**
B.S.E. Biomedical Engineering, Arizona State University (May 2026)
[github.com/ldharwal-asu](https://github.com/ldharwal-asu) | dharwallakshya@gmail.com
