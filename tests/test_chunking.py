# Tests for src/kestreldesk/rag/chunking.py
# Run them with:  python -m pytest

from pathlib import Path

from kestreldesk.rag.chunking import (
    MAX_CHUNK_TOKENS,
    VALID_DOMAINS,
    count_tokens,
    load_all_chunks,
    make_slug,
    read_front_matter,
    split_into_sections,
    split_long_text,
)

# tests/ is next to data/, so go up one folder and then into data/kb
KB_FOLDER = Path(__file__).parent.parent / "data" / "kb"


# ---------- Tests on small, made-up examples ----------

def test_read_front_matter():
    file_text = "---\ntitle: Test Doc\ndomain: it\n---\n# Test Doc\n\n## First\nHello"
    metadata, body = read_front_matter(file_text)

    assert metadata["title"] == "Test Doc"
    assert metadata["domain"] == "it"
    assert "## First" in body


def test_read_front_matter_missing_block():
    file_text = "# A document without front matter"

    error_was_raised = False
    try:
        read_front_matter(file_text)
    except ValueError:
        error_was_raised = True

    assert error_was_raised


def test_split_into_sections():
    body = "# Title\n\nintro text\n\n## First\nline one\n\n## Second\nline two\n### Sub heading\nline three"
    sections = split_into_sections(body)

    assert len(sections) == 2
    assert sections[0]["heading"] == "First"
    assert sections[0]["content"] == "line one"
    # A "###" heading should stay inside its "##" section
    assert sections[1]["heading"] == "Second"
    assert "### Sub heading" in sections[1]["content"]


def test_split_long_text_short_text_is_not_split():
    pieces = split_long_text("A short paragraph.", 100)
    assert pieces == ["A short paragraph."]


def test_split_long_text_long_text_is_split_at_paragraphs():
    # Make 10 paragraphs of about 50 tokens each (about 500 tokens in total)
    paragraphs = []
    for number in range(10):
        paragraphs.append("Paragraph " + str(number) + ". " + "word " * 50)
    long_text = "\n\n".join(paragraphs)

    pieces = split_long_text(long_text, 120)

    assert len(pieces) > 1
    for piece in pieces:
        assert count_tokens(piece) <= 120
    # Nothing should be lost: joining the pieces gives back the original text
    assert "\n\n".join(pieces) == long_text


def test_make_slug():
    assert make_slug("If your account is locked") == "if-your-account-is-locked"
    assert make_slug("Step 1: choose your tax regime (April)") == "step-1-choose-your-tax-regime-april"


# ---------- Tests on the real knowledge base ----------

def test_knowledge_base_has_enough_chunks():
    chunks = load_all_chunks(KB_FOLDER)
    # The requirements ask for at least 30 entries
    assert len(chunks) >= 30


def test_chunk_ids_are_unique():
    chunks = load_all_chunks(KB_FOLDER)

    seen_ids = []
    for chunk in chunks:
        assert chunk["id"] not in seen_ids, "Duplicate chunk id: " + chunk["id"]
        seen_ids.append(chunk["id"])


def test_chunks_are_not_too_long():
    chunks = load_all_chunks(KB_FOLDER)

    for chunk in chunks:
        assert count_tokens(chunk["text"]) <= MAX_CHUNK_TOKENS, chunk["id"] + " is too long"


def test_every_chunk_starts_with_title_and_section():
    chunks = load_all_chunks(KB_FOLDER)

    for chunk in chunks:
        expected_start = chunk["title"] + " > " + chunk["section"]
        assert chunk["text"].startswith(expected_start)


def test_every_chunk_has_a_valid_domain():
    chunks = load_all_chunks(KB_FOLDER)

    for chunk in chunks:
        assert chunk["domain"] in VALID_DOMAINS


def test_sources_use_forward_slashes():
    # On Windows, paths use "\". Our sources must always use "/" so they
    # match the expected_sources in data/eval/golden_qa.jsonl.
    chunks = load_all_chunks(KB_FOLDER)

    for chunk in chunks:
        assert "\\" not in chunk["source"]
