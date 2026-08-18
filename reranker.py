"""Cross-encoder reranking for hybrid retrieval candidates."""

from __future__ import annotations

from typing import Any, Protocol

from config import SETTINGS
from medassist_logging import get_logger

logger = get_logger("reranker")

DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_cross_encoder = None


class CrossEncoderLike(Protocol):
    def predict(self, pairs: list[tuple[str, str]]) -> list[float]: ...


def get_cross_encoder(model_name: str | None = None) -> CrossEncoderLike:
    global _cross_encoder
    if _cross_encoder is None:
        from sentence_transformers import CrossEncoder

        resolved = model_name or SETTINGS.reranker_model
        logger.info("loading_cross_encoder model=%s", resolved)
        _cross_encoder = CrossEncoder(resolved)
    return _cross_encoder


def reset_cross_encoder_cache() -> None:
    global _cross_encoder
    _cross_encoder = None


def rerank_candidates(
    question: str,
    candidates: list[dict[str, Any]],
    top_k: int,
    *,
    model_name: str | None = None,
    cross_encoder: CrossEncoderLike | None = None,
) -> list[dict[str, Any]]:
    """Re-score (query, chunk) pairs with a cross-encoder and return top_k."""
    if not candidates:
        return []

    if len(candidates) <= top_k and cross_encoder is None and not SETTINGS.reranker_enabled:
        return candidates[:top_k]

    encoder = cross_encoder or get_cross_encoder(model_name)
    pairs = [(question, str(row.get("text", ""))) for row in candidates]
    scores = encoder.predict(pairs)

    ranked: list[dict[str, Any]] = []
    for row, score in zip(candidates, scores):
        enriched = dict(row)
        enriched["reranker_score"] = float(score)
        ranked.append(enriched)

    ranked.sort(key=lambda item: item["reranker_score"], reverse=True)
    logger.info(
        "rerank_completed candidates=%s top_k=%s best_score=%.3f",
        len(candidates),
        top_k,
        ranked[0]["reranker_score"] if ranked else 0.0,
    )
    return ranked[:top_k]
