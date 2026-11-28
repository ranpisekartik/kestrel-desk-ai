# Tests for src/kestreldesk/tickets/jira_client.py
#
# These tests never talk to the real Jira: we replace requests.request with a
# fake that records what we sent and returns a reply we choose.
#
# The last tests use the real Jira (read-only) and are skipped unless:
#     PowerShell:  $env:RUN_JIRA_TESTS = "1"; python -m pytest

import json
import os

import pytest
import requests

from kestreldesk.tickets import jira_client
from kestreldesk.tickets.jira_client import (
    JiraAuthError,
    JiraError,
    JiraUnavailableError,
)


class FakeResponse:
    """Looks enough like a requests Response for our code."""

    def __init__(self, status_code, body=None):
        self.status_code = status_code
        if body is None:
            self.text = ""
        elif isinstance(body, str):
            self.text = body
        else:
            self.text = json.dumps(body)

    def json(self):
        return json.loads(self.text)


def use_fake_jira(monkeypatch, replies):
    """
    Replace requests.request with a fake.

    replies: a list of FakeResponse objects (or exceptions to raise),
             used one after another.
    Returns a list that records every request we sent.
    """
    sent = []
    replies = list(replies)

    def fake_request(method, url, **kwargs):
        sent.append({"method": method, "url": url, "json": kwargs.get("json"), "params": kwargs.get("params")})
        reply = replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(jira_client.requests, "request", fake_request)
    # Don't really wait between retries during tests
    monkeypatch.setattr(jira_client.time, "sleep", lambda seconds: None)
    return sent


# ---------- Small helpers ----------

def test_make_requester_label():
    assert jira_client.make_requester_label(" Jane.Doe@Company.com ") == "requester_jane_doe_company_com"


def test_is_valid_email():
    assert jira_client.is_valid_email("jane.doe@company.com")
    assert not jira_client.is_valid_email("jane.doe")
    assert not jira_client.is_valid_email("jane doe@company.com")
    assert not jira_client.is_valid_email("jane@company")
    assert not jira_client.is_valid_email("@company.com")
    assert not jira_client.is_valid_email("a@@company.com")
    assert not jira_client.is_valid_email(None)


def test_is_valid_ticket_key():
    assert jira_client.is_valid_ticket_key("IT-12")
    assert not jira_client.is_valid_ticket_key("IT-")
    assert not jira_client.is_valid_ticket_key("HR-12")
    assert not jira_client.is_valid_ticket_key("IT-12 OR 1=1")
    assert not jira_client.is_valid_ticket_key(None)


def test_text_to_adf_and_back():
    text = "Requested by: jane@company.com\n\nMonitor flickers."
    adf = jira_client.text_to_adf(text)

    assert adf["type"] == "doc"
    assert len(adf["content"]) == 3
    assert jira_client.adf_to_text(adf) == text


def test_adf_to_text_handles_odd_input():
    assert jira_client.adf_to_text(None) == ""
    assert jira_client.adf_to_text("plain old comment") == "plain old comment"


# ---------- create_ticket ----------

def test_create_ticket_sends_the_right_fields(monkeypatch):
    sent = use_fake_jira(monkeypatch, [FakeResponse(201, {"key": "IT-7", "id": "10007"})])

    ticket = jira_client.create_ticket(
        "Jane.Doe@Company.com", "Monitor flickering", "Flickers for two days.", "IT", "Critical"
    )

    assert ticket["key"] == "IT-7"
    assert ticket["url"].endswith("/browse/IT-7")

    fields = sent[0]["json"]["fields"]
    assert sent[0]["method"] == "POST"
    assert sent[0]["url"].endswith("/rest/api/3/issue")
    assert fields["summary"] == "Monitor flickering"
    assert fields["priority"] == {"name": "Highest"}          # Critical -> Highest
    assert "requester_jane_doe_company_com" in fields["labels"]
    assert "category_it" in fields["labels"]
    assert "jane.doe@company.com" in jira_client.adf_to_text(fields["description"])


def test_create_ticket_defaults_for_unknown_category_and_priority(monkeypatch):
    sent = use_fake_jira(monkeypatch, [FakeResponse(201, {"key": "IT-8"})])

    jira_client.create_ticket("a@b.com", "Summary", "Description", category="Facilities", priority="urgent!!")

    fields = sent[0]["json"]["fields"]
    assert fields["priority"] == {"name": "Medium"}
    assert "category_it" in fields["labels"]


def test_create_ticket_shortens_long_summary(monkeypatch):
    sent = use_fake_jira(monkeypatch, [FakeResponse(201, {"key": "IT-9"})])

    jira_client.create_ticket("a@b.com", "x" * 400 + "\nsecond line", "Description")

    summary = sent[0]["json"]["fields"]["summary"]
    assert len(summary) == 255
    assert "\n" not in summary


def test_create_ticket_rejects_bad_input_without_calling_jira(monkeypatch):
    sent = use_fake_jira(monkeypatch, [])

    for bad_call in [
        lambda: jira_client.create_ticket("not-an-email", "Summary", "Description"),
        lambda: jira_client.create_ticket("a@b.com", "   ", "Description"),
        lambda: jira_client.create_ticket("a@b.com", "Summary", ""),
    ]:
        with pytest.raises(ValueError):
            bad_call()

    assert sent == []


# ---------- Errors and retries ----------

def test_retries_when_jira_is_down_then_succeeds(monkeypatch):
    sent = use_fake_jira(monkeypatch, [
        FakeResponse(503, "Service Unavailable"),
        requests.exceptions.ConnectionError(),
        FakeResponse(201, {"key": "IT-10"}),
    ])

    ticket = jira_client.create_ticket("a@b.com", "Summary", "Description")

    assert ticket["key"] == "IT-10"
    assert len(sent) == 3


def test_gives_up_after_retries(monkeypatch):
    use_fake_jira(monkeypatch, [
        requests.exceptions.Timeout(),
        requests.exceptions.Timeout(),
        requests.exceptions.Timeout(),
    ])

    with pytest.raises(JiraUnavailableError):
        jira_client.find_tickets_by_email("a@b.com")


def test_wrong_token_is_not_retried(monkeypatch):
    sent = use_fake_jira(monkeypatch, [FakeResponse(401, "Unauthorized")])

    with pytest.raises(JiraAuthError):
        jira_client.find_tickets_by_email("a@b.com")
    assert len(sent) == 1


def test_not_found_raises_jira_error(monkeypatch):
    use_fake_jira(monkeypatch, [FakeResponse(404, {"errorMessages": ["Issue does not exist"]})])

    with pytest.raises(JiraError):
        jira_client.get_ticket_details("IT-999")


def test_reply_that_is_not_json(monkeypatch):
    use_fake_jira(monkeypatch, [FakeResponse(200, "<html>oops</html>")])

    with pytest.raises(JiraError):
        jira_client.find_tickets_by_email("a@b.com")


# ---------- find_tickets_by_email ----------

def make_issue(key, summary, status, category="In Progress"):
    return {
        "key": key,
        "fields": {
            "summary": summary,
            "status": {"name": status, "statusCategory": {"name": category}},
            "priority": {"name": "Medium"},
            "created": "2026-11-20T10:00:00.000+0530",
            "updated": "2026-11-21T10:00:00.000+0530",
        },
    }


def test_find_tickets_by_email(monkeypatch):
    sent = use_fake_jira(monkeypatch, [FakeResponse(200, {"issues": [
        make_issue("IT-2", "VPN issue", "In Progress"),
        make_issue("IT-1", "Monitor flickering", "Done", "Done"),
    ]})])

    tickets = jira_client.find_tickets_by_email("Jane.Doe@company.com")

    assert len(tickets) == 2
    assert tickets[0]["key"] == "IT-2"
    assert tickets[0]["status"] == "In Progress"
    assert tickets[1]["status_category"] == "Done"
    assert tickets[0]["url"].endswith("/browse/IT-2")
    assert sent[0]["url"].endswith("/rest/api/3/search/jql")
    assert 'labels = "requester_jane_doe_company_com"' in sent[0]["json"]["jql"]


def test_find_tickets_when_there_are_none(monkeypatch):
    use_fake_jira(monkeypatch, [FakeResponse(200, {"issues": []})])

    assert jira_client.find_tickets_by_email("nobody@company.com") == []


def test_find_tickets_rejects_bad_email(monkeypatch):
    use_fake_jira(monkeypatch, [])

    with pytest.raises(ValueError):
        jira_client.find_tickets_by_email("jane")


# ---------- get_ticket_details ----------

def make_issue_with_labels(labels):
    issue = make_issue("IT-2", "VPN issue", "In Progress")
    issue["fields"]["labels"] = labels
    return issue


def test_get_ticket_details_with_comments(monkeypatch):
    comment_reply = {"comments": [{
        "author": {"displayName": "Ravi (IT)"},
        "created": "2026-11-21T09:00:00.000+0530",
        "body": jira_client.text_to_adf("Replacement monitor ordered."),
    }]}
    sent = use_fake_jira(monkeypatch, [
        FakeResponse(200, make_issue_with_labels(["requester_jane_doe_company_com"])),
        FakeResponse(200, comment_reply),
    ])

    details = jira_client.get_ticket_details("it-2", email="jane.doe@company.com")

    assert details["key"] == "IT-2"
    assert details["status"] == "In Progress"
    assert details["comments"] == [{
        "author": "Ravi (IT)",
        "created": "2026-11-21T09:00:00.000+0530",
        "text": "Replacement monitor ordered.",
    }]
    assert sent[1]["params"]["orderBy"] == "-created"


def test_get_ticket_details_of_someone_else_is_refused(monkeypatch):
    sent = use_fake_jira(monkeypatch, [
        FakeResponse(200, make_issue_with_labels(["requester_someone_else_company_com"])),
    ])

    with pytest.raises(JiraError):
        jira_client.get_ticket_details("IT-2", email="jane.doe@company.com")
    # We must not even fetch the comments
    assert len(sent) == 1


def test_get_ticket_details_rejects_bad_key(monkeypatch):
    sent = use_fake_jira(monkeypatch, [])

    with pytest.raises(ValueError):
        jira_client.get_ticket_details("IT-2 OR 1=1")
    assert sent == []


# ---------- move_ticket ----------

def test_move_ticket_uses_the_matching_transition(monkeypatch):
    transitions = {"transitions": [
        {"id": "21", "to": {"name": "In Progress"}},
        {"id": "31", "to": {"name": "Done"}},
    ]}
    sent = use_fake_jira(monkeypatch, [FakeResponse(200, transitions), FakeResponse(204)])

    jira_client.move_ticket("IT-2", "done")

    assert sent[1]["json"] == {"transition": {"id": "31"}}


def test_move_ticket_to_unknown_status(monkeypatch):
    use_fake_jira(monkeypatch, [FakeResponse(200, {"transitions": []})])

    with pytest.raises(JiraError):
        jira_client.move_ticket("IT-2", "Closed")


# ---------- Real Jira, read-only (skipped by default) ----------

needs_jira = pytest.mark.skipif(
    os.environ.get("RUN_JIRA_TESTS") != "1",
    reason="Uses the real Jira. Set RUN_JIRA_TESTS=1 to run.",
)


@needs_jira
def test_real_jira_search_for_unknown_email_returns_empty_list():
    tickets = jira_client.find_tickets_by_email("nobody.at.all@example.com")
    assert tickets == []


@needs_jira
def test_real_jira_unknown_ticket_raises_jira_error():
    with pytest.raises(JiraError):
        jira_client.get_ticket_details("IT-999999")
