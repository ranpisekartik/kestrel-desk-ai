# Tests for the whole LangGraph graph (src/kestreldesk/agents).
#
# We run the REAL graph, but replace everything that talks to the outside
# world with fakes:
#   - the LLM calls in nodes.py (router, ticket agent, smalltalk)
#   - the knowledge base answerer
#   - the Jira client
# So the tests are free, fast and always give the same result, and they
# check the conversation flows from the requirements PDF step by step.

import pytest
from langchain_core.messages import AIMessage

from kestreldesk.agents import chat, nodes
from kestreldesk.agents.graph import build_graph
from kestreldesk.agents.state import RouterDecision
from kestreldesk.tickets.jira_client import JiraUnavailableError


# ---------------------------------------------------------------------
#  Fakes
# ---------------------------------------------------------------------

class FakeWorld:
    """Holds the fake replies and records what was called."""

    def __init__(self):
        self.router_replies = []      # RouterDecision objects, used one per turn
        self.ticket_replies = []      # AIMessage objects for the ticket agent
        self.kb_answers = {}          # question -> answerer reply
        self.tickets = {}             # email -> list of tickets
        self.details = {}             # key -> ticket details
        self.created = []             # tickets created in "Jira"
        self.jira_down = False
        self.kb_calls = []


def route(*intents, it="", hr=""):
    return RouterDecision(intents=list(intents), it_question=it, hr_question=hr)


def tool_call(summary, description, category="IT", priority="Medium"):
    return AIMessage(content="", tool_calls=[{
        "name": "create_support_ticket",
        "args": {"summary": summary, "description": description, "category": category, "priority": priority},
        "id": "call_1",
    }])


def answered(text, title="Doc", section="Section"):
    return {"escalate": False, "reason": None, "answer": text,
            "citations": [{"source": "x.md", "title": title, "section": section}], "top_score": 0.99}


def escalated():
    return {"escalate": True, "reason": "low_score", "answer": "", "citations": [], "top_score": 0.01}


@pytest.fixture
def world(monkeypatch):
    w = FakeWorld()

    def fake_router(messages):
        return w.router_replies.pop(0)

    def fake_ticket_llm(messages):
        return w.ticket_replies.pop(0)

    def fake_smalltalk(messages):
        return "Hello! How can I help you today?"

    def fake_answer_question(question, domains=None):
        w.kb_calls.append((question, domains))
        return w.kb_answers.get(question, escalated())

    def fake_create_ticket(email, summary, description, category="IT", priority="Medium"):
        if w.jira_down:
            raise JiraUnavailableError("down")
        key = "IT-" + str(10 + len(w.created))
        w.created.append({"email": email, "summary": summary, "description": description,
                          "category": category, "priority": priority, "key": key})
        return {"key": key, "url": "https://jira/browse/" + key}

    def fake_find_tickets(email):
        if w.jira_down:
            raise JiraUnavailableError("down")
        return w.tickets.get(email, [])

    def fake_get_details(key, email=None):
        return w.details[key]

    monkeypatch.setattr(nodes, "ask_router_llm", fake_router)
    monkeypatch.setattr(nodes, "ask_ticket_llm", fake_ticket_llm)
    monkeypatch.setattr(nodes, "ask_smalltalk_llm", fake_smalltalk)
    monkeypatch.setattr(nodes.answerer, "answer_question", fake_answer_question)
    monkeypatch.setattr(nodes.jira_client, "create_ticket", fake_create_ticket)
    monkeypatch.setattr(nodes.jira_client, "find_tickets_by_email", fake_find_tickets)
    monkeypatch.setattr(nodes.jira_client, "get_ticket_details", fake_get_details)

    # A fresh graph (with a fresh memory) for every test
    monkeypatch.setattr(chat, "loaded_graph", build_graph())
    return w


JANE = "jane.doe@kestrelcloud.com"

JANE_TICKETS = [
    {"key": "IT-2", "summary": "VPN disconnects every hour", "status": "Done",
     "created": "2026-11-28T10:00:00.000+0530"},
    {"key": "IT-1", "summary": "Monitor flickering", "status": "In Progress",
     "created": "2026-11-27T10:00:00.000+0530"},
]

DETAILS = {
    "IT-1": {"key": "IT-1", "summary": "Monitor flickering", "status": "In Progress", "priority": "Medium",
             "url": "https://jira/browse/IT-1",
             "comments": [{"author": "IT", "created": "2026-11-28T09:00:00.000+0530",
                           "text": "Replacement monitor ordered, delivery by Thursday."}]},
    "IT-2": {"key": "IT-2", "summary": "VPN disconnects every hour", "status": "Done", "priority": "High",
             "url": "https://jira/browse/IT-2", "comments": []},
}


# ---------------------------------------------------------------------
#  Flow A: answered from the knowledge base
# ---------------------------------------------------------------------

def test_flow_a_question_answered_with_sources(world):
    world.router_replies = [route("it_question", it="How do I reset my password?")]
    world.kb_answers["How do I reset my password?"] = answered(
        "Go to https://passwords.kestrelcloud.com and click Forgot password.",
        "Password Reset and Account Unlock", "How to reset your password",
    )
    session = chat.new_session()

    reply = chat.send_message(session, "Hi, how do I reset my password?")

    assert "passwords.kestrelcloud.com" in reply
    assert "Sources: Password Reset and Account Unlock > How to reset your password" in reply
    assert session["waiting"] is False
    # The IT agent searched the IT domains
    assert world.kb_calls[0][1] == ["it", "general"]


def test_it_and_hr_questions_in_one_message_run_in_parallel(world):
    world.router_replies = [route("it_question", "hr_question", it="Reset password?", hr="Sick leave days?")]
    world.kb_answers["Reset password?"] = answered("Use the Password Portal.")
    world.kb_answers["Sick leave days?"] = answered("You get 10 sick days.")

    reply = chat.send_message(chat.new_session(), "How do I reset my password and how many sick days do I get?")

    assert "**IT:** Use the Password Portal." in reply
    assert "**HR:** You get 10 sick days." in reply


def test_smalltalk(world):
    world.router_replies = [route("smalltalk")]
    reply = chat.send_message(chat.new_session(), "hello")
    assert reply == "Hello! How can I help you today?"


# ---------------------------------------------------------------------
#  Flow B: not answerable -> offer -> email -> confirm -> ticket created
# ---------------------------------------------------------------------

def test_flow_b_full_ticket_creation(world):
    world.router_replies = [
        route("it_question", it="My monitor has been flickering for two days"),
        route("create_ticket"),
    ]
    world.ticket_replies = [tool_call("Monitor flickering", "Monitor flickers for two days.")]
    session = chat.new_session()

    # 1. Not in the knowledge base -> we offer a ticket (and nothing is created)
    reply = chat.send_message(session, "My monitor has been flickering for two days.")
    assert "Would you like me to raise a support ticket" in reply
    assert world.created == []

    # 2. "Yes" -> we don't know the email yet, so the graph pauses to ask
    reply = chat.send_message(session, "Yes please")
    assert "email" in reply.lower()
    assert session["waiting"] is True

    # 3. The email -> the graph shows the draft and pauses again (human in the loop)
    reply = chat.send_message(session, "Sure, jane.doe@kestrelcloud.com")
    assert "Here is the ticket I will create for you" in reply
    assert "Monitor flickering" in reply
    assert JANE in reply
    assert world.created == []

    # 4. "Yes" -> now the ticket is created, and we get the key and link
    reply = chat.send_message(session, "yes")
    assert "IT-10" in reply
    assert "https://jira/browse/IT-10" in reply
    assert session["waiting"] is False
    assert len(world.created) == 1
    assert world.created[0]["email"] == JANE
    assert "My monitor has been flickering for two days" in world.created[0]["description"]


def test_ticket_is_not_created_when_employee_says_no(world):
    world.router_replies = [route("create_ticket")]
    world.ticket_replies = [tool_call("Laptop broken", "Screen cracked.")]
    session = chat.new_session()

    chat.send_message(session, "Please raise a ticket, my laptop screen is cracked. jane.doe@kestrelcloud.com")
    reply = chat.send_message(session, "no")

    assert "haven't created the ticket" in reply
    assert world.created == []


def test_email_is_not_asked_again_in_the_same_session(world):
    world.router_replies = [route("create_ticket"), route("create_ticket")]
    world.ticket_replies = [tool_call("Problem one", "First."), tool_call("Problem two", "Second.")]
    session = chat.new_session()

    chat.send_message(session, "raise a ticket: problem one")
    chat.send_message(session, JANE)              # answer to "what's your email?"
    chat.send_message(session, "yes")             # confirm ticket 1

    reply = chat.send_message(session, "raise another ticket: problem two")
    # Straight to the confirmation: no email question this time
    assert "Here is the ticket I will create for you" in reply
    chat.send_message(session, "yes")
    assert len(world.created) == 2
    assert world.created[1]["email"] == JANE


def test_invalid_email_is_asked_again(world):
    world.router_replies = [route("create_ticket")]
    world.ticket_replies = [tool_call("Problem", "Details.")]
    session = chat.new_session()

    chat.send_message(session, "raise a ticket please, my keyboard is broken")
    reply = chat.send_message(session, "jane at kestrelcloud")
    assert "doesn't look like a valid email" in reply

    reply = chat.send_message(session, JANE)
    assert "Here is the ticket I will create for you" in reply


def test_change_request_updates_the_draft(world):
    world.router_replies = [route("create_ticket")]
    world.ticket_replies = [
        tool_call("Keyboard broken", "Keys stuck.", priority="Medium"),
        tool_call("Keyboard broken", "Keys stuck.", priority="High"),
    ]
    session = chat.new_session()

    chat.send_message(session, "raise a ticket, my keyboard is broken, " + JANE)
    reply = chat.send_message(session, "make it high priority")
    assert "Priority: High" in reply
    chat.send_message(session, "yes")
    assert world.created[0]["priority"] == "High"


def test_ticket_agent_asks_for_details_first(world):
    world.router_replies = [route("create_ticket"), route("create_ticket")]
    world.ticket_replies = [
        AIMessage(content="Sure! What problem are you having?"),
        tool_call("Printer jam", "Printer on 4th floor jams."),
    ]
    session = chat.new_session()

    reply = chat.send_message(session, "I want to raise a ticket")
    assert reply == "Sure! What problem are you having?"
    assert session["waiting"] is False

    reply = chat.send_message(session, "The printer on the 4th floor keeps jamming. " + JANE)
    assert "Printer jam" in reply


def test_declining_the_offer(world):
    world.router_replies = [route("it_question", it="Is there parking?"), route("decline_ticket")]
    session = chat.new_session()

    chat.send_message(session, "Is there parking at the office?")
    reply = chat.send_message(session, "no thanks")

    assert "won't raise a ticket" in reply


def test_jira_down_when_creating(world):
    world.router_replies = [route("create_ticket")]
    world.ticket_replies = [tool_call("Problem", "Details.")]
    world.jira_down = True
    session = chat.new_session()

    chat.send_message(session, "raise a ticket: VPN broken " + JANE)
    reply = chat.send_message(session, "yes")

    assert "can't reach our ticketing system" in reply
    assert session["waiting"] is False


# ---------------------------------------------------------------------
#  Flow C: ticket status
# ---------------------------------------------------------------------

def test_flow_c_status_with_the_ticket_named_in_the_question(world):
    world.router_replies = [route("ticket_status")]
    world.tickets[JANE] = JANE_TICKETS
    world.details = DETAILS
    session = chat.new_session()

    reply = chat.send_message(session, "Any updates on my monitor ticket?")
    assert "email" in reply.lower()

    reply = chat.send_message(session, JANE)
    assert "IT-1: Monitor flickering" in reply
    assert "Status: In Progress" in reply
    assert "Replacement monitor ordered" in reply


def test_status_with_several_tickets_asks_which_one(world):
    world.router_replies = [route("ticket_status")]
    world.tickets[JANE] = JANE_TICKETS
    world.details = DETAILS
    session = chat.new_session()

    reply = chat.send_message(session, "what's the status of my tickets? " + JANE)
    assert "I found 2 tickets" in reply
    assert "1. IT-2" in reply and "2. IT-1" in reply
    assert session["waiting"] is True

    reply = chat.send_message(session, "2")
    assert "IT-1: Monitor flickering" in reply


def test_status_with_no_tickets(world):
    world.router_replies = [route("ticket_status")]
    reply = chat.send_message(chat.new_session(), "status of my ticket? nobody@kestrelcloud.com")
    assert "couldn't find any tickets" in reply


def test_status_when_jira_is_down(world):
    world.router_replies = [route("ticket_status")]
    world.jira_down = True
    reply = chat.send_message(chat.new_session(), "ticket status please " + JANE)
    assert "can't reach our ticketing system" in reply


# ---------------------------------------------------------------------
#  Robustness
# ---------------------------------------------------------------------

def test_empty_message(world):
    reply = chat.send_message(chat.new_session(), "   ")
    assert "Please type a message" in reply


def test_router_failure_falls_back_to_searching_everything(world, monkeypatch):
    def broken_router(messages):
        raise RuntimeError("LLM down")
    monkeypatch.setattr(nodes, "ask_router_llm", broken_router)
    world.kb_answers["How many sick days?"] = answered("You get 10 sick days.")

    reply = chat.send_message(chat.new_session(), "How many sick days?")

    assert "10 sick days" in reply
    assert world.kb_calls[0][1] is None   # searched all domains


def test_knowledge_agent_failure_gives_polite_message(world, monkeypatch):
    def broken_answerer(question, domains=None):
        raise RuntimeError("OpenAI down")
    monkeypatch.setattr(nodes.answerer, "answer_question", broken_answerer)
    world.router_replies = [route("hr_question", hr="Sick days?")]

    reply = chat.send_message(chat.new_session(), "Sick days?")
    assert "technical problem" in reply


def test_very_long_message_is_shortened(world):
    world.router_replies = [route("smalltalk")]
    reply = chat.send_message(chat.new_session(), "a" * 50000)
    assert reply == "Hello! How can I help you today?"


def test_conversation_is_remembered_between_turns(world):
    world.router_replies = [route("smalltalk"), route("smalltalk")]
    session = chat.new_session()
    chat.send_message(session, "hello")
    chat.send_message(session, "thanks")

    state = chat.get_graph().get_state({"configurable": {"thread_id": session["thread_id"]}}).values
    # 2 employee messages + 2 replies are all saved in the conversation
    assert len(state["messages"]) == 4
