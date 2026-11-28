# Tests for src/kestreldesk/rag/answerer.py
#
# Most tests replace the real LLM with a fake one (using pytest's
# "monkeypatch"), so they are free and always give the same result.
# The last tests call the real OpenAI API and are skipped unless:
#
#     PowerShell:  $env:RUN_API_TESTS = "1"; python -m pytest

import json
import os

import pytest

from kestreldesk.rag import answerer


def fake_result(source, text, probability):
    """Make a result that looks like one from retrieve()."""
    return {
        "chunk": {
            "source": source,
            "title": "Title of " + source,
            "section": "Some section",
            "text": text,
        },
        "rerank_probability": probability,
    }


def use_fake_llm(monkeypatch, reply):
    """
    Replace answerer.ask_llm with a fake that returns `reply`.
    Returns a list that records every user message sent to the fake LLM.
    """
    calls = []

    def fake_ask_llm(system_prompt, user_message):
        calls.append(user_message)
        if isinstance(reply, str):
            return reply
        return json.dumps(reply)

    monkeypatch.setattr(answerer, "ask_llm", fake_ask_llm)
    return calls


GOOD_RESULTS = [
    fake_result("hr/leave_policy.md", "Sick leave: 10 days per year.", 0.99),
    fake_result("hr/leave_policy.md", "Casual leave: 10 days per year.", 0.40),
]


# ---------- Layers (a) and (b): no LLM call should happen ----------

def test_no_results_escalates(monkeypatch):
    calls = use_fake_llm(monkeypatch, {"answerable": True, "answer": "x", "citations": [1]})

    reply = answerer.answer_from_results("anything", [])

    assert reply["escalate"] is True
    assert reply["reason"] == "no_results"
    assert len(calls) == 0


def test_low_score_escalates_without_calling_the_llm(monkeypatch):
    calls = use_fake_llm(monkeypatch, {"answerable": True, "answer": "x", "citations": [1]})
    results = [fake_result("it/vpn.md", "VPN text", 0.05)]

    reply = answerer.answer_from_results("monitor flickering", results)

    assert reply["escalate"] is True
    assert reply["reason"] == "low_score"
    assert reply["top_score"] == 0.05
    assert len(calls) == 0


def test_score_exactly_at_threshold_is_not_low(monkeypatch):
    use_fake_llm(monkeypatch, {"answerable": True, "answer": "Yes.", "citations": [1]})
    results = [fake_result("it/vpn.md", "VPN text", answerer.RERANK_THRESHOLD)]

    reply = answerer.answer_from_results("question", results)

    assert reply["escalate"] is False


# ---------- Layer (c): what the LLM says ----------

def test_good_answer_with_citation(monkeypatch):
    use_fake_llm(monkeypatch, {"answerable": True, "answer": " You get 10 sick days. ", "citations": [1]})

    reply = answerer.answer_from_results("How many sick days?", GOOD_RESULTS)

    assert reply["escalate"] is False
    assert reply["reason"] is None
    assert reply["answer"] == "You get 10 sick days."
    assert reply["citations"] == [
        {"source": "hr/leave_policy.md", "title": "Title of hr/leave_policy.md", "section": "Some section"}
    ]


def test_llm_says_not_answerable(monkeypatch):
    use_fake_llm(monkeypatch, {"answerable": False, "answer": "", "citations": []})

    reply = answerer.answer_from_results("Is there a sabbatical?", GOOD_RESULTS)

    assert reply["escalate"] is True
    assert reply["reason"] == "llm_not_answerable"


def test_answerable_but_empty_answer_escalates(monkeypatch):
    use_fake_llm(monkeypatch, {"answerable": True, "answer": "   ", "citations": [1]})

    reply = answerer.answer_from_results("question", GOOD_RESULTS)

    assert reply["escalate"] is True
    assert reply["reason"] == "llm_not_answerable"


def test_answer_without_citations_escalates(monkeypatch):
    use_fake_llm(monkeypatch, {"answerable": True, "answer": "Probably 12 days.", "citations": []})

    reply = answerer.answer_from_results("question", GOOD_RESULTS)

    assert reply["escalate"] is True
    assert reply["reason"] == "no_citations"


def test_made_up_citation_numbers_are_ignored(monkeypatch):
    # We only sent 2 documents, so 0, 7 and -1 are not real
    use_fake_llm(monkeypatch, {"answerable": True, "answer": "Answer.", "citations": [0, 7, -1]})

    reply = answerer.answer_from_results("question", GOOD_RESULTS)

    assert reply["escalate"] is True
    assert reply["reason"] == "no_citations"


def test_duplicate_citations_are_listed_once(monkeypatch):
    use_fake_llm(monkeypatch, {"answerable": True, "answer": "Answer.", "citations": [2, 2, 1]})

    reply = answerer.answer_from_results("question", GOOD_RESULTS)

    assert len(reply["citations"]) == 2
    assert reply["citations"][0]["source"] == "hr/leave_policy.md"


def test_bad_json_from_llm_escalates(monkeypatch):
    use_fake_llm(monkeypatch, "this is not json")

    reply = answerer.answer_from_results("question", GOOD_RESULTS)

    assert reply["escalate"] is True
    assert reply["reason"] == "bad_llm_output"


def test_empty_reply_from_llm_escalates(monkeypatch):
    # The API can return None as the message content (for example on a refusal)
    def fake_ask_llm(system_prompt, user_message):
        return None
    monkeypatch.setattr(answerer, "ask_llm", fake_ask_llm)

    reply = answerer.answer_from_results("question", GOOD_RESULTS)

    assert reply["escalate"] is True
    assert reply["reason"] == "bad_llm_output"


def test_json_that_is_not_an_object_escalates(monkeypatch):
    use_fake_llm(monkeypatch, "[1, 2, 3]")

    reply = answerer.answer_from_results("question", GOOD_RESULTS)

    assert reply["escalate"] is True
    assert reply["reason"] == "bad_llm_output"


def test_wrong_field_types_do_not_crash(monkeypatch):
    # answer is a number, citations is a string: nothing usable
    use_fake_llm(monkeypatch, {"answerable": True, "answer": 42, "citations": "1"})

    reply = answerer.answer_from_results("question", GOOD_RESULTS)

    assert reply["escalate"] is True
    assert reply["reason"] == "llm_not_answerable"


def test_true_is_not_accepted_as_citation_number(monkeypatch):
    # True == 1 in Python, but it is not a real document number
    use_fake_llm(monkeypatch, {"answerable": True, "answer": "Answer.", "citations": [True]})

    reply = answerer.answer_from_results("question", GOOD_RESULTS)

    assert reply["escalate"] is True
    assert reply["reason"] == "no_citations"


# ---------- The message we send to the LLM ----------

def test_user_message_contains_numbered_documents_and_question():
    message = answerer.build_user_message("How many sick days?", GOOD_RESULTS)

    assert '<document number="1" source="hr/leave_policy.md">' in message
    assert '<document number="2" source="hr/leave_policy.md">' in message
    assert "Sick leave: 10 days per year." in message
    assert message.endswith("Question: How many sick days?")


def test_only_the_top_chunks_are_sent(monkeypatch):
    calls = use_fake_llm(monkeypatch, {"answerable": False, "answer": "", "citations": []})
    many_results = []
    for i in range(8):
        many_results.append(fake_result("doc" + str(i) + ".md", "text " + str(i), 0.9))

    answerer.answer_from_results("question", many_results)

    sent_message = calls[0]
    assert 'number="5"' in sent_message
    assert 'number="6"' not in sent_message


def test_empty_question_escalates_without_searching():
    reply = answerer.answer_question("   ")
    assert reply["escalate"] is True
    assert reply["reason"] == "no_results"


# ---------- Real OpenAI calls (skipped by default) ----------

needs_api = pytest.mark.skipif(
    os.environ.get("RUN_API_TESTS") != "1",
    reason="Calls the OpenAI API. Set RUN_API_TESTS=1 to run.",
)


@needs_api
def test_real_answer_for_sick_leave():
    reply = answerer.answer_question("How many sick leaves do I get per year?", domains=["hr", "onboarding", "payroll", "general"])

    assert reply["escalate"] is False
    assert "10" in reply["answer"]
    assert reply["citations"][0]["source"] == "hr/leave_policy.md"


@needs_api
def test_real_near_miss_esop_acquisition_is_escalated():
    # The re-ranker scores this 0.97, so only the LLM layer can catch it
    reply = answerer.answer_question("What happens to my ESOPs if Kestrel Cloud gets acquired?", domains=["hr", "onboarding", "payroll", "general"])

    assert reply["escalate"] is True
    assert reply["reason"] == "llm_not_answerable"
