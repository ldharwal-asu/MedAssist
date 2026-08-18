"""Structured logging setup for MedAssist Edge."""

from __future__ import annotations

import logging
import sys
from typing import Any

_CONFIGURED = False


def setup_logging(level: str = "INFO") -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return

    root = logging.getLogger("medassist")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stderr)
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    root.addHandler(handler)
    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"medassist.{name}")


def log_query_event(
    logger: logging.Logger,
    *,
    question: str,
    duration_seconds: float,
    source_count: int,
    chunk_count: int,
    manual_scope: str | None = None,
    error: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "event": "query",
        "duration_seconds": round(duration_seconds, 2),
        "source_count": source_count,
        "chunk_count": chunk_count,
        "question_chars": len(question),
        "manual_scope": manual_scope or "all",
    }
    if error:
        payload["error"] = error
        logger.error("query_failed %s", payload)
        return
    logger.info("query_completed %s", payload)
