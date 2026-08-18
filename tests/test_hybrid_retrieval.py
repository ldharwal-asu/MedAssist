from pathlib import Path

from hybrid_retrieval import reciprocal_rank_fusion, tokenize
from library_store import infer_manual_defaults
from query_engine import (
    chunk_text,
    format_structured_citations,
    is_procedure_question,
    passes_evidence_gate,
)


def test_tokenize_preserves_error_codes() -> None:
    tokens = tokenize("Siemens error E-47 kVp test")
    assert "e-47" in tokens
    assert "kvp" in tokens


def test_reciprocal_rank_fusion_merges_lists() -> None:
    list_a = [
        {"chunk_id": "a", "text": "alpha", "metadata": {"source": "a.pdf"}},
        {"chunk_id": "b", "text": "beta", "metadata": {"source": "b.pdf"}},
    ]
    list_b = [
        {"chunk_id": "b", "text": "beta", "metadata": {"source": "b.pdf"}},
        {"chunk_id": "c", "text": "gamma", "metadata": {"source": "c.pdf"}},
    ]
    fused = reciprocal_rank_fusion([list_a, list_b], top_k=2)
    ids = [row["chunk_id"] for row in fused]
    assert ids[0] == "b"
    assert len(fused) == 2


def test_infer_manual_defaults_who() -> None:
    defaults = infer_manual_defaults(Path("WHO_XRay_Equipment_Maintenance_and_Repairs_Workbook.pdf"))
    assert defaults["source_tier"] == "authoritative"
    assert defaults["retrieval_enabled"] is True
    assert defaults["manufacturer"] == "WHO"


def test_infer_manual_defaults_excluded_brochure() -> None:
    defaults = infer_manual_defaults(Path("Siemens_Ysio_Product_Brochure.pdf"))
    assert defaults["retrieval_enabled"] is False
    assert defaults["source_tier"] == "excluded"


def test_chunk_text_keeps_numbered_procedure_together() -> None:
    text = "Intro paragraph.\n1. Switch on the generator.\n2. Wait for warm-up.\n3. Verify exposure."
    chunks = chunk_text(text, chunk_size=200, chunk_overlap=20)
    assert any("1. Switch on the generator." in chunk for chunk in chunks)


def test_is_procedure_question() -> None:
    assert is_procedure_question("What is the tube warm-up procedure?")
    assert not is_procedure_question("What is the part number for the tube?")


def test_passes_evidence_gate_with_strong_vector_match() -> None:
    rows = [{"distance": 0.35, "bm25_score": 0.5, "metadata": {"source": "a.pdf", "page": 1}}]
    ok, reason = passes_evidence_gate(rows)
    assert ok is True
    assert reason == "sufficient"


def test_passes_evidence_gate_rejects_weak_matches() -> None:
    rows = [{"distance": 0.95, "bm25_score": 0.1, "fusion_score": 0.005, "metadata": {}}]
    ok, reason = passes_evidence_gate(rows)
    assert ok is False
    assert reason.startswith("weak_evidence")


def test_format_structured_citations() -> None:
    rows = [
        {
            "metadata": {
                "manual_title": "WHO Workbook",
                "source": "WHO_XRay.pdf",
                "page": 12,
                "source_tier": "authoritative",
            }
        }
    ]
    citations = format_structured_citations(rows)
    assert citations[0]["label"] == "WHO Workbook (p. 12)"
    assert citations[0]["source_tier"] == "authoritative"
