from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

# ChromaDB telemetry can crash on some Python versions; disable before import.
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
import fitz
import ollama
from sentence_transformers import SentenceTransformer

from config import SETTINGS
from hybrid_retrieval import BM25CorpusIndex, reciprocal_rank_fusion
from medassist_logging import get_logger, log_query_event, setup_logging
from reranker import rerank_candidates

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MANUALS_DIR = SETTINGS.manuals_dir
DEFAULT_CHROMA_DIR = SETTINGS.chroma_dir
DEFAULT_COLLECTION = SETTINGS.collection_name
DEFAULT_OLLAMA_MODEL = SETTINGS.ollama_model
DEFAULT_EMBED_MODEL = SETTINGS.embed_model
INDEX_STATUS_PATH = ROOT_DIR / "data" / "library" / "index_status.json"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}
PROCEDURE_SPLIT_PATTERN = re.compile(
    r"(?=\n(?:\d+\.\s|Step\s+\d+[:\.]|\(\d+\)\s|•\s|-\s))",
    re.IGNORECASE,
)
PROCEDURE_KEYWORDS = (
    "procedure",
    "step by step",
    "how to",
    "warm-up",
    "warm up",
    "calibration",
    "qc test",
    "quality control",
    "checklist",
    "troubleshoot",
)

setup_logging(SETTINGS.log_level)
logger = get_logger("query_engine")

if SETTINGS.ollama_host:
    os.environ.setdefault("OLLAMA_HOST", SETTINGS.ollama_host)


@dataclass(frozen=True)
class ManualChunk:
    chunk_id: str
    text: str
    metadata: dict[str, Any]


class EmbeddingBackend:
    def __init__(self, model_name: str = DEFAULT_EMBED_MODEL) -> None:
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        embeddings = self._model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return embeddings.tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


class ChromaManualStore:
    def __init__(
        self,
        persist_dir: Path = DEFAULT_CHROMA_DIR,
        collection_name: str = DEFAULT_COLLECTION,
    ) -> None:
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=chromadb.Settings(anonymized_telemetry=False),
        )
        self.collection_name = collection_name
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def reset(self) -> None:
        try:
            self.client.delete_collection(self.collection_name)
        except Exception:
            pass

        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self.collection.count()

    def upsert_chunks(
        self,
        chunks: list[ManualChunk],
        embedding_backend: EmbeddingBackend,
        batch_size: int = 32,
    ) -> int:
        total = 0
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            texts = [chunk.text for chunk in batch]
            embeddings = embedding_backend.embed_documents(texts)
            self.collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                documents=texts,
                metadatas=[chunk.metadata for chunk in batch],
                embeddings=embeddings,
            )
            total += len(batch)
        return total

    def query(
        self,
        question: str,
        embedding_backend: EmbeddingBackend,
        n_results: int = 4,
        where_filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if self.count() == 0:
            return []

        result = self.collection.query(
            query_embeddings=[embedding_backend.embed_query(question)],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
            where=where_filters,
        )

        documents = result.get("documents", [[]])[0]
        metadatas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        rows: list[dict[str, Any]] = []
        for document, metadata, distance in zip(documents, metadatas, distances):
            rows.append(
                {
                    "text": document,
                    "metadata": metadata or {},
                    "distance": distance,
                }
            )
        return rows


def discover_manuals(manuals_dir: Path = DEFAULT_MANUALS_DIR) -> list[Path]:
    manuals_dir = Path(manuals_dir)
    if not manuals_dir.exists():
        return []

    def _is_indexable(path: Path) -> bool:
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            return False
        parts = path.relative_to(manuals_dir).parts
        if parts and parts[0].startswith("_"):
            return False
        return True

    return sorted(path for path in manuals_dir.rglob("*") if _is_indexable(path))


def ingest_manual_files(
    manual_paths: list[Path],
    persist_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    embedding_model: str = DEFAULT_EMBED_MODEL,
    chunk_size: int = SETTINGS.chunk_size,
    chunk_overlap: int = SETTINGS.chunk_overlap,
    reset: bool = False,
    metadata_by_path: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    started_at = perf_counter()
    embedding_backend = EmbeddingBackend(model_name=embedding_model)
    store = ChromaManualStore(
        persist_dir=persist_dir,
        collection_name=collection_name,
    )

    if reset:
        store.reset()

    indexed_files: list[dict[str, Any]] = []
    total_chunks = 0
    all_chunks: list[ManualChunk] = []

    for manual_path in manual_paths:
        manual_metadata = {}
        if metadata_by_path:
            resolved_path = str(Path(manual_path).resolve())
            manual_metadata = metadata_by_path.get(resolved_path, {})

        if manual_metadata.get("retrieval_enabled") is False:
            logger.info("ingest_skipped file=%s reason=retrieval_disabled", manual_path.name)
            continue

        chunks = load_manual_chunks(
            manual_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            manual_metadata=manual_metadata,
        )
        inserted = store.upsert_chunks(chunks, embedding_backend)
        indexed_files.append({"file": manual_path.name, "chunks": inserted})
        total_chunks += inserted
        all_chunks.extend(chunks)

    bm25_index = BM25CorpusIndex()
    if reset:
        bm25_index.reset()
    if all_chunks:
        if reset:
            bm25_index.build(all_chunks)
        else:
            bm25_index.load()
            bm25_index.append_chunks(all_chunks)

    logger.info(
        "ingest_completed files=%s total_chunks=%s duration_seconds=%.2f",
        len(indexed_files),
        total_chunks,
        perf_counter() - started_at,
    )
    write_index_status(total_chunks, collection_name)

    return {
        "files": indexed_files,
        "total_chunks": total_chunks,
        "collection": collection_name,
    }


def normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.replace("\x00", "").splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned.strip()


def split_procedural_sections(text: str) -> list[str]:
    normalized = normalize_text(text)
    if not normalized:
        return []

    sections = [part.strip() for part in PROCEDURE_SPLIT_PATTERN.split(normalized) if part.strip()]
    if len(sections) <= 1:
        return [normalized]
    return sections


def chunk_text(text: str, chunk_size: int = 750, chunk_overlap: int = 150) -> list[str]:
    normalized = normalize_text(text)
    if not normalized:
        return []

    sections = split_procedural_sections(normalized)
    chunks: list[str] = []
    for section in sections:
        if len(section) <= int(chunk_size * 1.25):
            chunks.append(section)
            continue

        start = 0
        length = len(section)
        while start < length:
            end = min(length, start + chunk_size)
            if end < length:
                split_at = section.rfind(" ", start + int(chunk_size * 0.6), end)
                if split_at > start:
                    end = split_at

            chunk = section[start:end].strip()
            if chunk:
                chunks.append(chunk)

            if end >= length:
                break

            start = max(end - chunk_overlap, start + 1)

    return chunks


def _build_chunk_id(source_name: str, page_number: int, chunk_index: int, text: str) -> str:
    digest = hashlib.sha1(
        f"{source_name}:{page_number}:{chunk_index}:{text}".encode("utf-8")
    ).hexdigest()
    return digest


def load_manual_chunks(
    manual_path: Path,
    chunk_size: int = 750,
    chunk_overlap: int = 150,
    manual_metadata: dict[str, Any] | None = None,
) -> list[ManualChunk]:
    manual_path = Path(manual_path)
    suffix = manual_path.suffix.lower()
    all_chunks: list[ManualChunk] = []
    normalized_manual_metadata = {
        key: value
        for key, value in (manual_metadata or {}).items()
        if isinstance(value, (str, int, float, bool)) and value not in ("", None)
    }

    if suffix == ".pdf":
        with fitz.open(manual_path) as document:
            for page_index, page in enumerate(document, start=1):
                page_text = normalize_text(page.get_text("text"))
                for chunk_index, chunk in enumerate(
                    chunk_text(page_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap),
                    start=1,
                ):
                    metadata = {
                        "source": manual_path.name,
                        "source_path": str(manual_path),
                        "page": page_index,
                        "chunk_index": chunk_index,
                    }
                    metadata.update(normalized_manual_metadata)
                    chunk_id = _build_chunk_id(
                        manual_path.name,
                        page_index,
                        chunk_index,
                        chunk,
                    )
                    metadata["chunk_id"] = chunk_id
                    all_chunks.append(
                        ManualChunk(
                            chunk_id=chunk_id,
                            text=chunk,
                            metadata=metadata,
                        )
                    )

    elif suffix in {".txt", ".md"}:
        raw_text = manual_path.read_text(encoding="utf-8", errors="ignore")
        for chunk_index, chunk in enumerate(
            chunk_text(raw_text, chunk_size=chunk_size, chunk_overlap=chunk_overlap),
            start=1,
        ):
            metadata = {
                "source": manual_path.name,
                "source_path": str(manual_path),
                "page": 1,
                "chunk_index": chunk_index,
            }
            metadata.update(normalized_manual_metadata)
            chunk_id = _build_chunk_id(manual_path.name, 1, chunk_index, chunk)
            metadata["chunk_id"] = chunk_id
            all_chunks.append(
                ManualChunk(
                    chunk_id=chunk_id,
                    text=chunk,
                    metadata=metadata,
                )
            )
    else:
        raise ValueError(f"Unsupported file type: {manual_path.suffix}")

    return all_chunks


def build_context(results: list[dict[str, Any]]) -> str:
    blocks: list[str] = []
    for index, row in enumerate(results, start=1):
        metadata = row.get("metadata", {})
        source_name = metadata.get("source", "unknown")
        page_number = metadata.get("page", "?")
        blocks.append(
            f"[Source {index}: {source_name}, page {page_number}]\n{row.get('text', '').strip()}"
        )
    return "\n\n".join(blocks)


def format_sources(results: list[dict[str, Any]]) -> list[str]:
    return [citation["label"] for citation in format_structured_citations(results)]


def format_structured_citations(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    seen: set[str] = set()
    citations: list[dict[str, Any]] = []
    for row in results:
        metadata = row.get("metadata", {})
        manual_title = metadata.get("manual_title") or metadata.get("source", "unknown")
        source_name = metadata.get("source", "unknown")
        page_number = metadata.get("page", "?")
        label = f"{manual_title} (p. {page_number})"
        dedupe_key = f"{source_name}:{page_number}"
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        citations.append(
            {
                "label": label,
                "manual_title": manual_title,
                "source": source_name,
                "page": page_number,
                "manufacturer": metadata.get("manufacturer", ""),
                "source_tier": metadata.get("source_tier", "standard"),
            }
        )
    return citations


def is_procedure_question(question: str) -> bool:
    lowered = question.lower()
    return any(keyword in lowered for keyword in PROCEDURE_KEYWORDS)


def passes_evidence_gate(results: list[dict[str, Any]]) -> tuple[bool, str]:
    if not results:
        return False, "no_matches"

    best_distance = min(
        (row.get("distance", 1.0) for row in results if row.get("distance") is not None),
        default=1.0,
    )
    best_bm25 = max((row.get("bm25_score", 0.0) for row in results), default=0.0)
    best_fusion = max((row.get("fusion_score", 0.0) for row in results), default=0.0)
    reranker_scores = [
        float(row["reranker_score"])
        for row in results
        if row.get("reranker_score") is not None
    ]
    best_reranker = max(reranker_scores, default=float("-inf"))

    vector_ok = best_distance <= SETTINGS.evidence_max_distance
    bm25_ok = best_bm25 >= SETTINGS.evidence_min_bm25_score
    fusion_ok = best_fusion >= 0.02
    reranker_ok = (
        bool(reranker_scores) and best_reranker >= SETTINGS.evidence_min_reranker_score
    )

    if vector_ok or bm25_ok or fusion_ok or reranker_ok:
        return True, "sufficient"

    reranker_note = f" reranker={best_reranker:.2f}" if reranker_scores else ""
    return False, (
        f"weak_evidence distance={best_distance:.3f} bm25={best_bm25:.2f}{reranker_note}"
    )


def insufficient_evidence_message(scope: str | None = None) -> str:
    scope_note = f" in {scope}" if scope else ""
    return (
        "I don't have enough supporting documentation"
        f"{scope_note} to answer that confidently. "
        "Try a more specific device name, error code, symptom, or QC procedure keyword."
    )


def write_index_status(total_chunks: int, collection_name: str = DEFAULT_COLLECTION) -> None:
    INDEX_STATUS_PATH.parent.mkdir(parents=True, exist_ok=True)
    INDEX_STATUS_PATH.write_text(
        json.dumps(
            {
                "indexed_chunks": total_chunks,
                "collection": collection_name,
                "embedding_model": DEFAULT_EMBED_MODEL,
                "hybrid_search": SETTINGS.hybrid_search_enabled,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def read_index_status() -> dict[str, Any] | None:
    if not INDEX_STATUS_PATH.exists():
        return None
    try:
        return json.loads(INDEX_STATUS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def lightweight_status(
    ollama_model: str = DEFAULT_OLLAMA_MODEL,
    embedding_model: str = DEFAULT_EMBED_MODEL,
    store: ChromaManualStore | None = None,
) -> dict[str, Any]:
    """Read index metadata without opening Chroma when possible."""
    cached = read_index_status()
    if cached is not None:
        return {
            "indexed_chunks": cached.get("indexed_chunks", 0),
            "ollama_model": ollama_model,
            "embedding_model": cached.get("embedding_model", embedding_model),
            "ollama_host": SETTINGS.ollama_host,
            "hybrid_search": cached.get("hybrid_search", SETTINGS.hybrid_search_enabled),
            "reranker_enabled": SETTINGS.reranker_enabled,
        }

    index_store = store or ChromaManualStore(
        persist_dir=DEFAULT_CHROMA_DIR,
        collection_name=DEFAULT_COLLECTION,
    )
    return {
        "indexed_chunks": index_store.count(),
        "ollama_model": ollama_model,
        "embedding_model": embedding_model,
        "ollama_host": SETTINGS.ollama_host,
        "hybrid_search": SETTINGS.hybrid_search_enabled,
        "reranker_enabled": SETTINGS.reranker_enabled,
    }


def _attach_chunk_ids(results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for row in results:
        metadata = row.get("metadata", {})
        chunk_id = row.get("chunk_id") or metadata.get("chunk_id")
        if chunk_id:
            row = dict(row)
            row["chunk_id"] = chunk_id
        enriched.append(row)
    return enriched


class MedAssistEngine:
    def __init__(
        self,
        persist_dir: Path = DEFAULT_CHROMA_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        ollama_model: str = DEFAULT_OLLAMA_MODEL,
        embedding_model: str = DEFAULT_EMBED_MODEL,
        retrieval_top_k: int = SETTINGS.retrieval_top_k,
    ) -> None:
        self.ollama_model = ollama_model
        self.embedding_model = embedding_model
        self.retrieval_top_k = retrieval_top_k
        self._embedding_backend: EmbeddingBackend | None = None
        self._bm25_index: BM25CorpusIndex | None = None
        self.store = ChromaManualStore(
            persist_dir=persist_dir,
            collection_name=collection_name,
        )

    @property
    def embedding_backend(self) -> EmbeddingBackend:
        if self._embedding_backend is None:
            self._embedding_backend = EmbeddingBackend(model_name=self.embedding_model)
        return self._embedding_backend

    @property
    def bm25_index(self) -> BM25CorpusIndex:
        if self._bm25_index is None:
            self._bm25_index = BM25CorpusIndex()
            self._bm25_index.load()
        return self._bm25_index

    def retrieve(
        self,
        question: str,
        n_results: int,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        candidate_k = max(n_results, SETTINGS.retrieval_candidate_k)
        vector_results = _attach_chunk_ids(
            self.store.query(
                question=question,
                embedding_backend=self.embedding_backend,
                n_results=candidate_k,
                where_filters=filters,
            )
        )

        fusion_top_k = (
            SETTINGS.rerank_candidate_k if SETTINGS.reranker_enabled else n_results
        )

        if SETTINGS.hybrid_search_enabled and len(self.bm25_index) > 0:
            bm25_results = self.bm25_index.search(
                question,
                n_results=max(candidate_k, SETTINGS.bm25_top_k),
                where_filters=filters,
            )
            for row in bm25_results:
                row.setdefault("metadata", {})["chunk_id"] = row.get("chunk_id")

            candidates = reciprocal_rank_fusion(
                [vector_results, bm25_results],
                top_k=fusion_top_k,
            )
        else:
            candidates = vector_results[:fusion_top_k]

        if SETTINGS.reranker_enabled and candidates:
            return rerank_candidates(question, candidates, top_k=n_results)

        return candidates[:n_results]

    def status(self) -> dict[str, Any]:
        return lightweight_status(
            ollama_model=self.ollama_model,
            embedding_model=self.embedding_model,
            store=self.store,
        )

    def answer(self, question: str, n_results: int | None = None) -> dict[str, Any]:
        return self.answer_with_filters(
            question=question,
            n_results=n_results or self.retrieval_top_k,
        )

    def answer_with_filters(
        self,
        question: str,
        n_results: int | None = None,
        filters: dict[str, Any] | None = None,
        manual_scope: str | None = None,
    ) -> dict[str, Any]:
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")

        if self.store.count() == 0:
            raise RuntimeError(
                "No manuals have been indexed yet. Add PDFs to data/manuals and run ingest.py."
            )

        started_at = perf_counter()
        top_k = n_results or self.retrieval_top_k

        try:
            retrieved = self.retrieve(question, top_k, filters=filters)
            evidence_ok, evidence_reason = passes_evidence_gate(retrieved)

            if not retrieved or not evidence_ok:
                log_query_event(
                    logger,
                    question=question,
                    duration_seconds=perf_counter() - started_at,
                    source_count=0,
                    chunk_count=len(retrieved),
                    manual_scope=manual_scope,
                )
                return {
                    "answer": insufficient_evidence_message(manual_scope),
                    "sources": format_sources(retrieved) if retrieved else [],
                    "citations": format_structured_citations(retrieved),
                    "matches": retrieved,
                    "evidence_ok": False,
                    "evidence_reason": evidence_reason,
                    "procedure_mode": is_procedure_question(question),
                }

            context = build_context(retrieved)
            procedure_mode = is_procedure_question(question)
            system_prompt = (
                "You are MedAssist Edge, an offline troubleshooting assistant for medical devices. "
                "Answer using only the provided documentation context. "
                "If the context is insufficient, say so plainly. "
                "Do not use outside knowledge. "
                "Do not invent support contacts, procedures, warnings, or troubleshooting steps "
                "that are not explicitly present in the context. "
                "Prefer concise, step-by-step guidance and mention the relevant source names."
            )
            answer_instructions = [
                "1. A direct answer grounded in the context.",
                "2. Immediate troubleshooting steps only if they are explicitly supported by the context.",
                "3. A short note when the documentation is incomplete.",
                "4. If the context does not provide steps, explicitly say that no supported steps were found.",
            ]
            if procedure_mode:
                answer_instructions[1] = (
                    "2. Use numbered steps when the context describes a procedure, warm-up, calibration, or QC test."
                )
            user_prompt = (
                "Documentation context:\n"
                f"{context}\n\n"
                "Question:\n"
                f"{question}\n\n"
                "Answer with:\n"
                + "\n".join(answer_instructions)
                + "\nDo not mention manufacturers, websites, or support teams unless the context explicitly does."
            )

            response = ollama.chat(
                model=self.ollama_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                options={"temperature": 0.1},
            )

            result = {
                "answer": response["message"]["content"].strip(),
                "sources": format_sources(retrieved),
                "citations": format_structured_citations(retrieved),
                "matches": retrieved,
                "evidence_ok": True,
                "evidence_reason": evidence_reason,
                "procedure_mode": procedure_mode,
            }
            log_query_event(
                logger,
                question=question,
                duration_seconds=perf_counter() - started_at,
                source_count=len(result["sources"]),
                chunk_count=len(retrieved),
                manual_scope=manual_scope,
            )
            return result
        except Exception as exc:
            log_query_event(
                logger,
                question=question,
                duration_seconds=perf_counter() - started_at,
                source_count=0,
                chunk_count=0,
                manual_scope=manual_scope,
                error=str(exc),
            )
            raise
