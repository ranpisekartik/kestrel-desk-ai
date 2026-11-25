# Tests for src/kestreldesk/rag/reranker.py
#
# The re-ranker model runs locally (no API cost), but it is slow to load
# the first time. The retrieve() tests also call OpenAI, so they are skipped
# unless you ask for them:
#
#     PowerShell:  $env:RUN_API_TESTS = "1"; python -m pytest

import os

import pytest

from kestreldesk.rag.reranker import rerank, retrieve, sigmoid


# ---------- Small examples ----------

def test_sigmoid():
    assert sigmoid(0) == 0.5
    assert sigmoid(10) > 0.99
    assert sigmoid(-10) < 0.01


def test_rerank_with_no_results():
    assert rerank("any question", []) == []


def test_rerank_puts_the_relevant_chunk_first():
    # Two fake results: the relevant one is given in SECOND place on purpose
    results = [
        {"id": "leave", "chunk": {"text": "Paternity leave is 2 weeks of paid leave."}},
        {"id": "password", "chunk": {"text": "To reset your password, go to the Password Portal and click Forgot password."}},
    ]

    reranked = rerank("How do I reset my password?", results)

    assert reranked[0]["id"] == "password"
    assert reranked[0]["rerank_probability"] > reranked[1]["rerank_probability"]


# ---------- The full pipeline (needs the OpenAI API) ----------

needs_api = pytest.mark.skipif(
    os.environ.get("RUN_API_TESTS") != "1",
    reason="Calls the OpenAI API. Set RUN_API_TESTS=1 to run.",
)


@needs_api
def test_hard_question_is_fixed_by_the_reranker():
    # Dense search, BM25 and RRF all ranked the VPN install sections above
    # the error table for this question. The re-ranker should fix it.
    results = retrieve("GlobalProtect says Portal does not exist")
    assert results[0]["id"] == "it/vpn.md#common-vpn-errors-and-fixes"


@needs_api
def test_answerable_question_scores_higher_than_a_gap():
    good = retrieve("How many sick leaves do I get?", domains=["hr", "general"])
    gap = retrieve("My monitor has been flickering for two days", domains=["it", "general"])

    assert good[0]["rerank_probability"] > gap[0]["rerank_probability"]
