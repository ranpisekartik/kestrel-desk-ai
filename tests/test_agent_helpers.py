# Tests for src/kestreldesk/agents/helpers.py (no LLM, no API: free and fast)

from langchain_core.messages import AIMessage, HumanMessage

from kestreldesk.agents.helpers import (
    conversation_as_text,
    find_email_in_text,
    format_sources,
    format_ticket_details,
    latest_user_message,
    pick_ticket,
    yes_or_no,
)

TICKETS = [
    {"key": "IT-2", "summary": "VPN disconnects every hour", "status": "Done", "created": "2026-11-28T10:00:00.000+0530"},
    {"key": "IT-1", "summary": "Monitor flickering", "status": "In Progress", "created": "2026-11-27T10:00:00.000+0530"},
]


def test_find_email_in_text():
    assert find_email_in_text("Sure, it's Jane.Doe@kestrelcloud.com.") == "jane.doe@kestrelcloud.com"
    assert find_email_in_text("<jane@kestrelcloud.com>") == "jane@kestrelcloud.com"
    assert find_email_in_text("my email is jane at kestrelcloud") == ""
    assert find_email_in_text("") == ""
    assert find_email_in_text(None) == ""


def test_yes_or_no():
    assert yes_or_no("yes") == "yes"
    assert yes_or_no("Yes please, go ahead!") == "yes"
    assert yes_or_no("sure") == "yes"
    assert yes_or_no("ok") == "yes"
    assert yes_or_no("no") == "no"
    assert yes_or_no("No thanks") == "no"
    assert yes_or_no("don't create it") == "no"
    assert yes_or_no("do not do it") == "no"
    assert yes_or_no("go ahead") == "yes"
    assert yes_or_no("cancel") == "no"
    assert yes_or_no("yes but make it high priority") == "other"
    assert yes_or_no("change the priority to high") == "other"
    assert yes_or_no("hmm") == "other"
    assert yes_or_no(None) == "other"


def test_pick_ticket_by_key():
    assert pick_ticket("what about IT-1?", TICKETS)["key"] == "IT-1"
    # "IT-12" must not match "IT-1"
    assert pick_ticket("IT-12 please", TICKETS) is None


def test_pick_ticket_by_number_only_when_allowed():
    assert pick_ticket("2", TICKETS, allow_numbers=True)["key"] == "IT-1"
    assert pick_ticket("the first one", TICKETS, allow_numbers=True)["key"] == "IT-2"
    assert pick_ticket("the last one", TICKETS, allow_numbers=True)["key"] == "IT-1"
    assert pick_ticket("9", TICKETS, allow_numbers=True) is None
    # In the first question, "2 days ago" must not be read as "ticket number 2"
    assert pick_ticket("my ticket from 2 days ago", TICKETS, allow_numbers=False) is None


def test_pick_ticket_by_summary_words():
    assert pick_ticket("Did anyone look at my VPN issue?", TICKETS)["key"] == "IT-2"
    assert pick_ticket("any update on the monitor?", TICKETS)["key"] == "IT-1"
    assert pick_ticket("what's the status of my ticket?", TICKETS) is None


def test_format_ticket_details_without_comments():
    details = {"key": "IT-3", "summary": "Payslip missing", "status": "Backlog", "priority": "Low",
               "url": "https://x/browse/IT-3", "comments": []}
    text = format_ticket_details(details)
    assert "IT-3: Payslip missing" in text
    assert "No updates from the support team yet." in text


def test_format_sources_lists_each_source_once():
    citations = [
        {"title": "Leave Policy", "section": "Sick leave", "source": "hr/leave_policy.md"},
        {"title": "Leave Policy", "section": "Sick leave", "source": "hr/leave_policy.md"},
        {"title": "Leave Policy", "section": "FAQ", "source": "hr/leave_policy.md"},
    ]
    assert format_sources(citations) == "Sources: Leave Policy > Sick leave; Leave Policy > FAQ"
    assert format_sources([]) == ""


def test_conversation_helpers():
    messages = [HumanMessage(content="hi"), AIMessage(content="Hello!"), HumanMessage(content="VPN?")]
    assert conversation_as_text(messages) == "Employee: hi\nKestrelDesk: Hello!\nEmployee: VPN?"
    assert latest_user_message(messages) == "VPN?"
    assert latest_user_message([]) == ""
