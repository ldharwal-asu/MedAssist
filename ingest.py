from __future__ import annotations

import argparse
from pathlib import Path

from config import SETTINGS
from library_store import manual_metadata_map, sync_manual_library
from query_engine import discover_manuals, ingest_manual_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ingest medical device manuals into the MedAssist Edge Chroma store."
    )
    parser.add_argument(
        "--manuals-dir",
        type=Path,
        default=SETTINGS.manuals_dir,
        help="Directory containing PDF, TXT, or Markdown manuals.",
    )
    parser.add_argument(
        "--persist-dir",
        type=Path,
        default=SETTINGS.chroma_dir,
        help="Directory used by ChromaDB for persistent storage.",
    )
    parser.add_argument(
        "--collection",
        default=SETTINGS.collection_name,
        help="Chroma collection name.",
    )
    parser.add_argument(
        "--embedding-model",
        default=SETTINGS.embed_model,
        help="Sentence Transformers model name used for embeddings.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=SETTINGS.chunk_size,
        help="Target characters per chunk.",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=SETTINGS.chunk_overlap,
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

    sync_manual_library(manuals)
    result = ingest_manual_files(
        manuals,
        persist_dir=args.persist_dir,
        collection_name=args.collection,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        reset=args.reset,
        metadata_by_path=manual_metadata_map(),
    )

    for item in result["files"]:
        print(f"Ingested {item['chunks']:>4} chunks from {item['file']}")

    print(
        "Done. Indexed "
        f"{result['total_chunks']} chunks from {len(manuals)} manuals into '{args.collection}'."
    )


if __name__ == "__main__":
    main()
