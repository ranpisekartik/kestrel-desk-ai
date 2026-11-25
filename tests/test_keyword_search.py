# Tests for src/kestreldesk/rag/keyword_search.py
# These tests don't call any API, so they are free and fast.

from pathlib import Path

from kestreldesk.rag.chunking import load_all_chunks
from kestreldesk.rag.keyword_search import (
    build_keyword_index,
    keyword_search,
    simplify_word,
    tokenize,
)

KB_FOLDER = Path(__file__).parent.parent / "data" / "kb"


def make_index_from_real_kb():
    # We build the index straight from the Markdown files, so these tests
    # don't need the ingest script to have been run first.
    chunks = load_all_chunks(KB_FOLDER)
    return build_keyword_index(chunks)


# ---------- Small examples ----------

def test_tokenize_removes_stop_words_and_symbols():
    words = tokenize("How do I reset my **Password**?")
    assert words == ["reset", "password"]


def test_tokenize_keeps_numbers():
    words = tokenize("Call ext. 2020")
    assert "2020" in words


def test_simplify_word():
    assert simplify_word("leaves") == "leave"
    assert simplify_word("process") == "process"   # "ss" is kept
    assert simplify_word("bus") == "bus"            # short words are kept


def test_question_with_only_stop_words_gives_no_results():
    index = make_index_from_real_kb()
    results = keyword_search(index, "how do I?")
    assert results == []


# ---------- Searching the real knowledge base ----------

def test_tokenize_keeps_not_and_no():
    # "not" and "no" matter in error messages, so they must not be removed
    words = tokenize("Portal does not exist")
    assert words == ["portal", "not", "exist"]


def test_exact_error_message_finds_the_error_table():
    # The error message on its own must find the VPN error table first.
    #
    # Note: the longer question "GlobalProtect says Portal does not exist"
    # does NOT find it first with BM25 alone, because "GlobalProtect" only
    # appears in the install sections. That question is tested later on the
    # full hybrid retriever (BM25 + dense + re-ranker).
    index = make_index_from_real_kb()
    results = keyword_search(index, "Portal does not exist")

    assert results[0]["id"] == "it/vpn.md#common-vpn-errors-and-fixes"


def test_plural_question_finds_sick_leave():
    # "leaves" in the question must match "leave" in the document
    index = make_index_from_real_kb()
    results = keyword_search(index, "How many sick leaves do I get?")

    top_three_ids = []
    for result in results[:3]:
        top_three_ids.append(result["id"])
    assert "hr/leave_policy.md#sick-leave" in top_three_ids


def test_domain_filter_only_returns_chosen_domains():
    index = make_index_from_real_kb()
    results = keyword_search(index, "password reset leave policy", how_many=20, domains=["hr"])

    assert len(results) > 0
    for result in results:
        assert result["chunk"]["domain"] == "hr"


def test_results_are_sorted_best_first():
    index = make_index_from_real_kb()
    results = keyword_search(index, "reimbursement receipts KestrelHub", how_many=10)

    for i in range(len(results) - 1):
        assert results[i]["score"] >= results[i + 1]["score"]
