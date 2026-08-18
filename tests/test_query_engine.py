from pathlib import Path

from query_engine import chunk_text, normalize_text


def test_normalize_text_strips_blank_lines() -> None:
    assert normalize_text("line one\n\n  line two  ") == "line one\nline two"


def test_chunk_text_respects_overlap() -> None:
    text = " ".join(["word"] * 200)
    chunks = chunk_text(text, chunk_size=100, chunk_overlap=20)
    assert len(chunks) > 1
    assert all(len(chunk) <= 100 for chunk in chunks)


def test_discover_manuals_finds_markdown(tmp_path: Path) -> None:
    from query_engine import discover_manuals

    manual = tmp_path / "sample.md"
    manual.write_text("# Test manual", encoding="utf-8")
    found = discover_manuals(tmp_path)
    assert len(found) == 1
    assert found[0].name == "sample.md"


def test_discover_manuals_skips_excluded_dir(tmp_path: Path) -> None:
    from query_engine import discover_manuals

    (tmp_path / "keep.md").write_text("# Keep", encoding="utf-8")
    excluded = tmp_path / "_excluded"
    excluded.mkdir()
    (excluded / "skip.md").write_text("# Skip", encoding="utf-8")
    found = discover_manuals(tmp_path)
    assert len(found) == 1
    assert found[0].name == "keep.md"
