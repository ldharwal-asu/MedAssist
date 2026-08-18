"""BM25 + vector hybrid retrieval with reciprocal rank fusion."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from config import SETTINGS
from medassist_logging import get_logger

logger = get_logger("hybrid_retrieval")

DEFAULT_INDEX_PATH = SETTINGS.library_path.parent / "bm25_corpus.json"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)?")


def tokenize(text: str) -> list[str]:
    return TOKEN_PATTERN.findall(text.lower())


def _tier_boost(metadata: dict[str, Any]) -> float:
    tier = str(metadata.get("source_tier", "standard")).lower()
    boosts = {
        "authoritative": SETTINGS.source_tier_boost_authoritative,
        "reference": SETTINGS.source_tier_boost_reference,
        "standard": 1.0,
        "excluded": 0.0,
    }
    return boosts.get(tier, 1.0)


class BM25CorpusIndex:
    """Persisted BM25 corpus aligned with Chroma chunk IDs."""

    def __init__(self, index_path: Path = DEFAULT_INDEX_PATH) -> None:
        self.index_path = Path(index_path)
        self.chunk_ids: list[str] = []
        self.documents: list[str] = []
        self.metadatas: list[dict[str, Any]] = []
        self._bm25 = None

    def __len__(self) -> int:
        return len(self.chunk_ids)

    def reset(self) -> None:
        self.chunk_ids = []
        self.documents = []
        self.metadatas = []
        self._bm25 = None
        if self.index_path.exists():
            self.index_path.unlink()

    def build(self, chunks: list[Any]) -> None:
        self.chunk_ids = [chunk.chunk_id for chunk in chunks]
        self.documents = [chunk.text for chunk in chunks]
        self.metadatas = [chunk.metadata for chunk in chunks]
        self._rebuild_bm25()
        self.save()

    def append_chunks(self, chunks: list[Any]) -> None:
        existing = set(self.chunk_ids)
        for chunk in chunks:
            if chunk.chunk_id in existing:
                continue
            self.chunk_ids.append(chunk.chunk_id)
            self.documents.append(chunk.text)
            self.metadatas.append(chunk.metadata)
            existing.add(chunk.chunk_id)
        self._rebuild_bm25()
        self.save()

    def _rebuild_bm25(self) -> None:
        if not self.documents:
            self._bm25 = None
            return
        from rank_bm25 import BM25Okapi

        tokenized = [tokenize(document) for document in self.documents]
        self._bm25 = BM25Okapi(tokenized)

    def save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "chunk_ids": self.chunk_ids,
            "documents": self.documents,
            "metadatas": self.metadatas,
        }
        self.index_path.write_text(json.dumps(payload), encoding="utf-8")

    def load(self) -> bool:
        if not self.index_path.exists():
            return False
        try:
            payload = json.loads(self.index_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return False

        self.chunk_ids = payload.get("chunk_ids", [])
        self.documents = payload.get("documents", [])
        self.metadatas = payload.get("metadatas", [])
        self._rebuild_bm25()
        return bool(self.documents)

    def _passes_filters(self, metadata: dict[str, Any], where_filters: dict[str, Any] | None) -> bool:
        if not where_filters:
            return True
        for key, expected in where_filters.items():
            if metadata.get(key) != expected:
                return False
        return True

    def search(
        self,
        question: str,
        n_results: int = 12,
        where_filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        if self._bm25 is None or not self.documents:
            return []

        scores = self._bm25.get_scores(tokenize(question))
        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index] * _tier_boost(self.metadatas[index]),
            reverse=True,
        )

        rows: list[dict[str, Any]] = []
        for index in ranked_indices:
            metadata = self.metadatas[index]
            if not self._passes_filters(metadata, where_filters):
                continue
            if metadata.get("retrieval_enabled") is False:
                continue
            rows.append(
                {
                    "text": self.documents[index],
                    "metadata": metadata,
                    "bm25_score": float(scores[index]),
                    "chunk_id": self.chunk_ids[index],
                }
            )
            if len(rows) >= n_results:
                break
        return rows


def reciprocal_rank_fusion(
    ranked_lists: list[list[dict[str, Any]]],
    *,
    top_k: int,
    id_key: str = "chunk_id",
    rrf_k: int = 60,
) -> list[dict[str, Any]]:
    """Merge multiple ranked result lists with RRF."""
    scores: dict[str, float] = {}
    rows_by_id: dict[str, dict[str, Any]] = {}

    for ranked in ranked_lists:
        for rank, row in enumerate(ranked, start=1):
            chunk_id = row.get(id_key) or row.get("metadata", {}).get("chunk_id")
            if not chunk_id:
                chunk_id = f"{row.get('metadata', {}).get('source')}:{row.get('metadata', {}).get('page')}:{rank}"
            scores[chunk_id] = scores.get(chunk_id, 0.0) + (1.0 / (rrf_k + rank))
            rows_by_id.setdefault(chunk_id, row)

    fused = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    merged: list[dict[str, Any]] = []
    for chunk_id, fusion_score in fused[:top_k]:
        row = dict(rows_by_id[chunk_id])
        row["fusion_score"] = fusion_score
        row["chunk_id"] = chunk_id
        merged.append(row)
    return merged
