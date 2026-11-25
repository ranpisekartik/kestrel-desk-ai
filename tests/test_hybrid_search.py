# Tests for src/kestreldesk/rag/hybrid_search.py
#
# The RRF tests are free and always run.
#
# The hybrid_search tests call the OpenAI API (to embed the question) and need
# the Chroma index from 'python scripts/ingest_kb.py'. They are skipped unless
# you ask for them:
#
#     PowerShell:  $env:RUN_API_TESTS = "1"; python -m pytest

import os

import pytest

from kestreldesk.rag.hybrid_search import hybrid_search, reciprocal_rank_fusion


# ---------- RRF on small made-up lists (free, always run) ----------

def test_rrf_with_one_list_keeps_the_order():
    merged = reciprocal_rank_fusion([["a", "b", "c"]])

    ids = []
    for pair in merged:
        ids.append(pair[0])
    assert ids == ["a", "b", "c"]


def test_rrf_score_formula():
    # "a" is 1st in both lists, so its score is 1/61 + 1/61
    merged = reciprocal_rank_fusion([["a"], ["a"]], k=60)
    assert merged[0][0] == "a"
    assert abs(merged[0][1] - (1 / 61 + 1 / 61)) < 0.000001


def test_rrf_rewards_chunks_found_by_both_searches():
    # "c" is never 1st, but it is in BOTH lists.
    # "a" and "x" are 1st, but each is in only ONE list.
    dense_list = ["a", "b", "c"]
    keyword_list = ["x", "c", "y"]

    merged = reciprocal_rank_fusion([dense_list, keyword_list])

    assert merged[0][0] == "c"


def test_rrf_with_empty_lists():
    merged = reciprocal_rank_fusion([[], []])
    assert merged == []


# ---------- hybrid_search on the real index (needs the OpenAI API) ----------

needs_api = pytest.mark.skipif(
    os.environ.get("RUN_API_TESTS") != "1",
    reason="Calls the OpenAI API. Set RUN_API_TESTS=1 to run.",
)


@needs_api
def test_hybrid_search_finds_the_password_reset_steps():
    results = hybrid_search("How do I reset my password?")
    assert results[0]["chunk"]["source"] == "it/password_reset.md"


@needs_api
def test_hybrid_search_domain_filter():
    results = hybrid_search("How do I reset my password?", domains=["hr"])

    for result in results:
        assert result["chunk"]["domain"] == "hr"


@needs_api
def test_hard_question_reaches_the_top_ten():
    # Both searches rank the VPN install sections above the error table for
    # this question (because of the word "GlobalProtect"). Hybrid search alone
    # can't fix that, but the right chunk must at least be in the top 10, so
    # the re-ranker (next step) gets a chance to move it to the top.
    results = hybrid_search("GlobalProtect says Portal does not exist")

    ids = []
    for result in results:
        ids.append(result["id"])
    assert "it/vpn.md#common-vpn-errors-and-fixes" in ids
