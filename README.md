# MedAssist Edge

MedAssist Edge is an offline AI diagnostic assistant for troubleshooting medical devices in low-resource settings. This repository starts with the two most useful modules from the product spec:

- A local retrieval-based troubleshooting assistant backed by indexed manuals
- A sensor anomaly dashboard for predictive-maintenance demos
- A manual library with metadata and scoped search
- A local case log for technician troubleshooting sessions

The stack is intentionally simple for the first buildable milestone:

- `PyMuPDF` reads manuals
- `Sentence Transformers` creates local embeddings
- `ChromaDB` stores and retrieves manual chunks
- `Ollama` runs the local language model
- `Streamlit` provides the interface
- `scikit-learn` and `Plotly` power the anomaly demo

## Project Layout

```text
MedAssist/
├── app.py
├── ingest.py
├── query_engine.py
├── anomaly_detector.py
├── requirements.txt
├── chroma_db/
└── data/
    ├── manuals/
    └── sensor_data/
```

## Quick Start

1. Create and activate a Python 3.10+ virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Make sure Ollama is installed locally and pull a model:

```bash
ollama pull llama3.2:3b
```

4. Place medical device manuals in `data/manuals/`.
5. Build the local vector store:

```bash
python ingest.py --reset
```

6. Launch the application:

```bash
streamlit run app.py
```

## Notes

- Supported ingestion formats: `.pdf`, `.txt`, `.md`
- Manuals can be uploaded and indexed from the Streamlit sidebar.
- The troubleshooting assistant can be scoped to a specific manual from the `Troubleshoot` tab.
- The `Manual Library` tab shows saved manuals and their metadata.
- The `Case Log` tab stores recent troubleshooting sessions locally in `data/logs/cases.jsonl`.
- The anomaly dashboard works immediately with built-in synthetic data, even before real sensor CSVs are available.
