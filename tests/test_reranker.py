"""Tests for cross-encoder reranking."""

from __future__ import annotations

from reranker import rerank_candidates


class MockCrossEncoder:
    def __init__(self, scores: list[float] | None = None) -> None:
        self.scores = scores
        self.last_pairs: list[tuple[str, str]] = []

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.last_pairs = pairs
        if self.scores is not None:
            return self.scores
        # Prefer chunks whose text contains "IAEA" for testing source disambiguation.
        return [
            8.0 if "IAEA" in passage else 2.0 if "WHO" in passage else 0.5
            for _, passage in pairs
        ]


def test_rerank_candidates_orders_by_score() -> None:
    candidates = [
        {"chunk_id": "a", "text": "WHO warm-up steps", "metadata": {"source": "who.pdf"}},
        {"chunk_id": "b", "text": "IAEA kVp QC test procedure", "metadata": {"source": "iaea.pdf"}},
        {"chunk_id": "c", "text": "WHO electrical safety", "metadata": {"source": "who.pdf"}},
    ]
    ranked = rerank_candidates(
        "kVp accuracy QC test",
        candidates,
        top_k=2,
        cross_encoder=MockCrossEncoder(),
    )
    assert len(ranked) == 2
    assert ranked[0]["chunk_id"] == "b"
    assert ranked[0]["reranker_score"] == 8.0
    assert "reranker_score" in ranked[1]


def test_rerank_candidates_preserves_existing_metadata() -> None:
    candidates = [
        {
            "chunk_id": "x",
            "text": "IAEA remote QC radiography",
            "metadata": {"source": "iaea.pdf", "page": 3},
            "fusion_score": 0.03,
            "distance": 0.4,
        }
    ]
    ranked = rerank_candidates(
        "remote automated quality control",
        candidates,
        top_k=1,
        cross_encoder=MockCrossEncoder([6.5]),
    )
    assert ranked[0]["metadata"]["page"] == 3
    assert ranked[0]["fusion_score"] == 0.03
    assert ranked[0]["reranker_score"] == 6.5


def test_passes_evidence_gate_accepts_strong_reranker_score() -> None:
    from query_engine import passes_evidence_gate

    rows = [
        {
            "distance": 0.95,
            "bm25_score": 0.1,
            "fusion_score": 0.005,
            "reranker_score": 6.2,
            "metadata": {},
        }
    ]
    ok, reason = passes_evidence_gate(rows)
    assert ok is True
    assert reason == "sufficient"
