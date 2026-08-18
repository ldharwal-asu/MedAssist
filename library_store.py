from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz

from config import ROOT_DIR, SETTINGS

DEFAULT_LIBRARY_PATH = SETTINGS.library_path
DEFAULT_SESSION_LOG_PATH = SETTINGS.case_log_path


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def load_json_file(path: Path, default: Any) -> Any:
    if not path.exists():
        return default

    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return default


def save_json_file(path: Path, payload: Any) -> None:
    ensure_parent(path)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def resolve_manual_path(source_path: str | Path) -> Path:
    path = Path(source_path)
    if path.is_absolute():
        return path.resolve()
    return (ROOT_DIR / path).resolve()


def manual_id_for_path(manual_path: Path) -> str:
    return hashlib.sha1(str(manual_path.resolve()).encode("utf-8")).hexdigest()[:12]


def infer_title(manual_path: Path) -> str:
    return manual_path.stem.replace("_", " ").replace("-", " ").strip()


def infer_manual_defaults(manual_path: Path) -> dict[str, Any]:
    """Apply filename-based manifest defaults for known public corpus files."""
    name = manual_path.name
    defaults: dict[str, Any] = {
        "retrieval_enabled": True,
        "source_tier": "standard",
    }

    if any(token in name for token in ("Brochure", "Customer_Story")):
        defaults.update(
            {
                "retrieval_enabled": False,
                "source_tier": "excluded",
            }
        )
    elif name.startswith("WHO_"):
        defaults.update(
            {
                "manufacturer": "WHO",
                "device_type": "X-ray",
                "source_tier": "authoritative",
            }
        )
    elif name.startswith("IAEA_"):
        defaults.update(
            {
                "manufacturer": "IAEA",
                "device_type": "X-ray QC",
                "source_tier": "authoritative",
            }
        )
    elif name.startswith("FDA_"):
        defaults.update(
            {
                "manufacturer": "FDA",
                "device_type": "Reference",
                "source_tier": "reference",
            }
        )
    elif "Siemens" in name or name.startswith("Siemens_"):
        defaults.update(
            {
                "manufacturer": "Siemens",
                "device_type": "X-ray",
                "source_tier": "reference",
            }
        )

    return defaults


def page_count_for_manual(manual_path: Path) -> int | None:
    if manual_path.suffix.lower() != ".pdf":
        return None

    try:
        with fitz.open(manual_path) as document:
            return len(document)
    except Exception:
        return None


def load_manual_library(path: Path = DEFAULT_LIBRARY_PATH) -> list[dict[str, Any]]:
    records = load_json_file(path, [])
    return sorted(records, key=lambda item: item.get("file_name", "").lower())


def save_manual_library(records: list[dict[str, Any]], path: Path = DEFAULT_LIBRARY_PATH) -> None:
    save_json_file(path, records)


def sync_manual_library(
    manual_paths: list[Path],
    shared_metadata: dict[str, Any] | None = None,
    path: Path = DEFAULT_LIBRARY_PATH,
) -> list[dict[str, Any]]:
    existing_records = load_manual_library(path)
    existing_by_path = {
        str(resolve_manual_path(record["source_path"])): record for record in existing_records
    }
    existing_by_name = {record.get("file_name", ""): record for record in existing_records}
    synced_records: list[dict[str, Any]] = []
    metadata = shared_metadata or {}

    for manual_path in manual_paths:
        resolved_path = str(Path(manual_path).resolve())
        existing = existing_by_path.get(resolved_path) or existing_by_name.get(manual_path.name, {})
        timestamp = utc_now_iso()
        filename_defaults = infer_manual_defaults(manual_path)

        record = {
            "manual_id": existing.get("manual_id", manual_id_for_path(manual_path)),
            "title": metadata.get("title") or existing.get("title") or infer_title(manual_path),
            "manufacturer": (
                metadata.get("manufacturer")
                or existing.get("manufacturer")
                or filename_defaults.get("manufacturer", "")
            ),
            "model": metadata.get("model") or existing.get("model") or "",
            "device_type": (
                metadata.get("device_type")
                or existing.get("device_type")
                or filename_defaults.get("device_type", "")
            ),
            "notes": metadata.get("notes") or existing.get("notes") or "",
            "source_tier": existing.get("source_tier", filename_defaults.get("source_tier", "standard")),
            "retrieval_enabled": existing.get(
                "retrieval_enabled", filename_defaults.get("retrieval_enabled", True)
            ),
            "file_name": manual_path.name,
            "source_path": str(Path("data/manuals") / manual_path.name),
            "extension": manual_path.suffix.lower(),
            "file_size_bytes": manual_path.stat().st_size if manual_path.exists() else 0,
            "page_count": page_count_for_manual(manual_path),
            "created_at": existing.get("created_at", timestamp),
            "updated_at": timestamp,
        }
        synced_records.append(record)

    save_manual_library(synced_records, path)
    return synced_records


def manual_metadata_map(path: Path = DEFAULT_LIBRARY_PATH) -> dict[str, dict[str, Any]]:
    metadata_by_path: dict[str, dict[str, Any]] = {}
    for record in load_manual_library(path):
        metadata_by_path[str(resolve_manual_path(record["source_path"]))] = {
            "manual_id": record["manual_id"],
            "manual_title": record.get("title", ""),
            "manufacturer": record.get("manufacturer", ""),
            "model": record.get("model", ""),
            "device_type": record.get("device_type", ""),
            "source_tier": record.get("source_tier", "standard"),
            "retrieval_enabled": bool(record.get("retrieval_enabled", True)),
        }
    return metadata_by_path


def append_case_log(
    question: str,
    answer: str,
    sources: list[str],
    selected_manual_id: str | None = None,
    selected_manual_label: str | None = None,
    duration_seconds: float | None = None,
    path: Path = DEFAULT_SESSION_LOG_PATH,
) -> dict[str, Any]:
    ensure_parent(path)
    entry = {
        "timestamp": utc_now_iso(),
        "question": question,
        "answer": answer,
        "sources": sources,
        "selected_manual_id": selected_manual_id,
        "selected_manual_label": selected_manual_label or "All manuals",
        "duration_seconds": round(duration_seconds, 2) if duration_seconds is not None else None,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")
    return entry


def load_case_log(
    limit: int | None = None,
    path: Path = DEFAULT_SESSION_LOG_PATH,
) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    entries: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue

    entries.sort(key=lambda item: item.get("timestamp", ""), reverse=True)
    if limit is not None:
        return entries[:limit]
    return entries
