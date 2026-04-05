from __future__ import annotations

import argparse
from pathlib import Path

from query_engine import (
    DEFAULT_CHROMA_DIR,
    DEFAULT_COLLECTION,
    DEFAULT_EMBED_MODEL,
    DEFAULT_MANUALS_DIR,
    discover_manuals,
    ingest_manual_files,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest medical device manuals into the MedAssist Edge Chroma store."
    )
    parser.add_argument(
        "--manuals-dir",
        type=Path,
        default=DEFAULT_MANUALS_DIR,
        help="Directory containing PDF, TXT, or Markdown manuals.",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=DEFAULT_CHROMA_DIR,
        help="Directory used by ChromaDB for persistent storage.",
    )
    parser.add_argument(
        "--collection",
        default=DEFAULT_COLLECTION,
        help="Chroma collection name.",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBED_MODEL,
        help="Sentence Transformers model name used for embeddings.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=750,
        help="Target characters per chunk.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=150,
        help="Chunk overlap in characters.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Clear the collection before ingesting new documents.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    manuals = discover_manuals(args.manuals_dir)
    if not manuals:
        print(f"No manuals found in {args.manuals_dir}")
        return

    result = ingest_manual_files(
        manuals,
        persist_dir=args.persist_dir,
        collection_name=args.collection,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        reset=args.reset,
    )

    for item in result["files"]:
        print(f"Ingested {item['chunks']:>4} chunks from {item['file']}")

    print(
        "Done. Indexed "
        f"{result['total_chunks']} chunks from {len(manuals)} manuals into '{args.collection}'."
    )


if __name__ == "__main__":
    main()
