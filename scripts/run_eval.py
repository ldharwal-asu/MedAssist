#!/usr/bin/env python3
"""Run retrieval evaluation against golden questions."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from config import SETTINGS
from library_store import manual_metadata_map, sync_manual_library
from query_engine import DEFAULT_MANUALS_DIR, MedAssistEngine, discover_manuals


def load_questions(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))


def source_hit(retrieved_sources: list[str], expected_tokens: list[str]) -> bool:
    joined = " | ".join(retrieved_sources).lower()
    return any(token.lower() in joined for token in expected_tokens)


def run_eval(
    questions_path: Path,
    top_k: int = 4,
    full_pipeline: bool = False,
) -> dict:
    manuals = discover_manuals(DEFAULT_MANUALS_DIR)
    sync_manual_library(manuals)
    engine = MedAssistEngine(retrieval_top_k=top_k)
    questions = load_questions(questions_path)

    retrieval_hits = 0
    evidence_passes = 0
    rows: list[dict] = []

    for item in questions:
        question = item["question"]
        expected = item.get("expected_sources", [])

        if full_pipeline:
            result = engine.answer(question, n_results=top_k)
            sources = result.get("sources", [])
            evidence_ok = result.get("evidence_ok", False)
        else:
            result = engine.retrieve(question, top_k)
            sources = [row.get("metadata", {}).get("source", "") for row in result]
            from query_engine import passes_evidence_gate

            evidence_ok, evidence_reason = passes_evidence_gate(result)
            result = {"evidence_reason": evidence_reason}

        hit = source_hit(sources, expected)
        retrieval_hits += int(hit)
        evidence_passes += int(evidence_ok)
        rows.append(
            {
                "id": item.get("id"),
                "question": question,
                "hit": hit,
                "evidence_ok": evidence_ok,
                "sources": sources[:top_k],
                "expected": expected,
                "evidence_reason": result.get("evidence_reason"),
            }
        )

    total = len(questions)
    iaea_rows = [row for row in rows if any("IAEA" in token for token in row.get("expected", []))]
    iaea_hits = sum(1 for row in iaea_rows if row["hit"])
    summary = {
        "questions": total,
        "retrieval_hit_rate": round(retrieval_hits / total, 3) if total else 0.0,
        "evidence_pass_rate": round(evidence_passes / total, 3) if total else 0.0,
        "iaea_hit_rate": round(iaea_hits / len(iaea_rows), 3) if iaea_rows else 0.0,
        "iaea_questions": len(iaea_rows),
        "top_k": top_k,
        "full_pipeline": full_pipeline,
        "reranker_enabled": SETTINGS.reranker_enabled,
        "hybrid_search": SETTINGS.hybrid_search_enabled,
        "rows": rows,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MedAssist retrieval quality.")
    parser.add_argument(
        "--questions",
        type=Path,
        default=ROOT / "data/eval/golden_questions.json",
    )
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Run full RAG pipeline including Ollama generation (slower).",
    )
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    summary = run_eval(args.questions, top_k=args.top_k, full_pipeline=args.full)
    print(
        f"Retrieval hit rate: {summary['retrieval_hit_rate']:.1%} "
        f"({summary['questions']} questions, top_k={summary['top_k']})"
    )
    print(f"Evidence pass rate: {summary['evidence_pass_rate']:.1%}")
    print(
        f"IAEA hit rate: {summary['iaea_hit_rate']:.1%} "
        f"({summary['iaea_questions']} IAEA-tagged questions)"
    )
    print(
        f"Settings: reranker={'on' if summary['reranker_enabled'] else 'off'}, "
        f"hybrid={'on' if summary['hybrid_search'] else 'off'}"
    )

    misses = [row for row in summary["rows"] if not row["hit"]]
    if misses:
        print("\nMisses:")
        for row in misses[:8]:
            print(f"  - {row['id']}: expected {row['expected']} got {row['sources'][:2]}")

    if args.json_out:
        args.json_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"\nWrote {args.json_out}")


if __name__ == "__main__":
    main()
