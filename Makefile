.PHONY: install ingest run test eval venv install-voice download-kokoro download-corpus

VENV ?= .venv
PYTHON_BIN ?= python3.12
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
STREAMLIT := $(VENV)/bin/streamlit

venv:
	@if ! command -v $(PYTHON_BIN) >/dev/null 2>&1; then \
		echo "ERROR: $(PYTHON_BIN) not found. Install Python 3.12 (brew install python@3.12)"; \
		exit 1; \
	fi
	$(PYTHON_BIN) -m venv $(VENV)
	@echo "Created venv with $$($(PYTHON) --version)"

install: venv
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

install-voice: install
	@echo "Voice dependencies installed (faster-whisper + kokoro-onnx)"

download-kokoro:
	$(PYTHON) -c "from voice import download_kokoro_models; download_kokoro_models(); print('Kokoro models ready.')"

download-corpus:
	$(PYTHON) scripts/download_xray_corpus.py

ingest:
	$(PYTHON) ingest.py --reset

run:
	@PY=$$($(PYTHON) -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")'); \
	if [ "$$PY" = "3.14" ] || [ "$$PY" = "3.13" ]; then \
		echo "WARNING: Python $$PY is unstable with ChromaDB. Recreate venv: rm -rf .venv && make install"; \
	fi
	TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 KMP_DUPLICATE_LIB_OK=TRUE \
		ANONYMIZED_TELEMETRY=False $(STREAMLIT) run app.py

test:
	$(PYTHON) -m pytest tests/ -q

eval:
	$(PYTHON) scripts/run_eval.py
