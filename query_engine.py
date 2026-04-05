from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import fitz
import ollama
from sentence_transformers import SentenceTransformer

ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_MANUALS_DIR = ROOT_DIR / "data" / "manuals"
DEFAULT_CHROMA_DIR = ROOT_DIR / "chroma_db"
DEFAULT_COLLECTION = "medassist_manuals"
DEFAULT_OLLAMA_MODEL = os.getenv("MEDASSIST_OLLAMA_MODEL", "llama3.2:3b")
DEFAULT_EMBED_MODEL = os.getenv("MEDASSIST_EMBED_MODEL", "all-MiniLM-L6-v2")
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}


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
        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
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

    return sorted(
        [
            path
            for path in manuals_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
        ]
    )


def ingest_manual_files(
    manual_paths: list[Path],
    persist_dir: Path = DEFAULT_CHROMA_DIR,
    collection_name: str = DEFAULT_COLLECTION,
    embedding_model: str = DEFAULT_EMBED_MODEL,
    chunk_size: int = 750,
    chunk_overlap: int = 150,
    reset: bool = False,
    metadata_by_path: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    embedding_backend = EmbeddingBackend(model_name=embedding_model)
    store = ChromaManualStore(
        persist_dir=persist_dir,
        collection_name=collection_name,
    )

    if reset:
        store.reset()

    indexed_files: list[dict[str, Any]] = []
    total_chunks = 0

    for manual_path in manual_paths:
        manual_metadata = {}
        if metadata_by_path:
            resolved_path = str(Path(manual_path).resolve())
            manual_metadata = metadata_by_path.get(resolved_path, {})
        chunks = load_manual_chunks(
            manual_path,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            manual_metadata=manual_metadata,
        )
        inserted = store.upsert_chunks(chunks, embedding_backend)
        indexed_files.append({"file": manual_path.name, "chunks": inserted})
        total_chunks += inserted

    return {
        "files": indexed_files,
        "total_chunks": total_chunks,
        "collection": collection_name,
    }


def normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.replace("\x00", "").splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned.strip()


def chunk_text(text: str, chunk_size: int = 750, chunk_overlap: int = 150) -> list[str]:
    normalized = normalize_text(text)
    if not normalized:
        return []

    chunks: list[str] = []
    start = 0
    length = len(normalized)

    while start < length:
        end = min(length, start + chunk_size)
        if end < length:
            split_at = normalized.rfind(" ", start + int(chunk_size * 0.6), end)
            if split_at > start:
                end = split_at

        chunk = normalized[start:end].strip()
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
                    all_chunks.append(
                        ManualChunk(
                            chunk_id=_build_chunk_id(
                                manual_path.name,
                                page_index,
                                chunk_index,
                                chunk,
                            ),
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
            all_chunks.append(
                ManualChunk(
                    chunk_id=_build_chunk_id(manual_path.name, 1, chunk_index, chunk),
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
    seen: set[str] = set()
    formatted: list[str] = []
    for row in results:
        metadata = row.get("metadata", {})
        label = f"{metadata.get('source', 'unknown')} (page {metadata.get('page', '?')})"
        if label not in seen:
            seen.add(label)
            formatted.append(label)
    return formatted


class MedAssistEngine:
    def __init__(
        self,
        persist_dir: Path = DEFAULT_CHROMA_DIR,
        collection_name: str = DEFAULT_COLLECTION,
        ollama_model: str = DEFAULT_OLLAMA_MODEL,
        embedding_model: str = DEFAULT_EMBED_MODEL,
    ) -> None:
        self.ollama_model = ollama_model
        self.embedding_backend = EmbeddingBackend(model_name=embedding_model)
        self.store = ChromaManualStore(
            persist_dir=persist_dir,
            collection_name=collection_name,
        )

    def status(self) -> dict[str, Any]:
        return {
            "indexed_chunks": self.store.count(),
            "ollama_model": self.ollama_model,
            "embedding_model": self.embedding_backend.model_name,
        }

    def answer(self, question: str, n_results: int = 4) -> dict[str, Any]:
        return self.answer_with_filters(question=question, n_results=n_results)

    def answer_with_filters(
        self,
        question: str,
        n_results: int = 4,
        filters: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")

        if self.store.count() == 0:
            raise RuntimeError(
                "No manuals have been indexed yet. Add PDFs to data/manuals and run ingest.py."
            )

        retrieved = self.store.query(
            question=question,
            embedding_backend=self.embedding_backend,
            n_results=n_results,
            where_filters=filters,
        )

        if not retrieved:
            return {
                "answer": (
                    "I could not find matching documentation in the local knowledge base. "
                    "Try a more specific device name, error code, or symptom."
                ),
                "sources": [],
                "matches": [],
            }

        context = build_context(retrieved)
        system_prompt = (
            "You are MedAssist Edge, an offline troubleshooting assistant for medical devices. "
            "Answer using only the provided documentation context. "
            "If the context is insufficient, say so plainly. "
            "Do not use outside knowledge. "
            "Do not invent support contacts, procedures, warnings, or troubleshooting steps "
            "that are not explicitly present in the context. "
            "Prefer concise, step-by-step guidance and mention the relevant source names."
        )
        user_prompt = (
            "Documentation context:\n"
            f"{context}\n\n"
            "Question:\n"
            f"{question}\n\n"
            "Answer with:\n"
            "1. A direct answer grounded in the context.\n"
            "2. Immediate troubleshooting steps only if they are explicitly supported by the context.\n"
            "3. A short note when the documentation is incomplete.\n"
            "4. If the context does not provide steps, explicitly say that no supported steps were found.\n"
            "Do not mention manufacturers, websites, or support teams unless the context explicitly does."
        )

        response = ollama.chat(
            model=self.ollama_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            options={"temperature": 0.1},
        )

        return {
            "answer": response["message"]["content"].strip(),
            "sources": format_sources(retrieved),
            "matches": retrieved,
        }
