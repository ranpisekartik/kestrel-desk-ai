# state.py
#
# The "state" is everything the graph remembers during a conversation.
# Every node gets the state and returns the parts it wants to change.
#
# Thanks to the checkpointer (see graph.py), the state is kept between turns,
# so we remember the employee's email and the conversation.

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


def add_or_reset_results(current_results, new_results):
    """
    How LangGraph should combine "agent_results" updates.

    - Several agents can run at the same time (IT and HR in parallel), and
      each adds its result to the list, so we ADD the lists together.
    - At the start of each turn the router sends None, which means
      "start again with an empty list".
    """
    if new_results is None:
        return []
    if current_results is None:
        current_results = []
    return current_results + new_results


class DeskState(TypedDict, total=False):
    # total=False means every key is optional, so nodes use state.get("key")

    # The whole conversation (HumanMessage / AIMessage).
    # add_messages appends new messages instead of replacing the list.
    messages: Annotated[list[AnyMessage], add_messages]

    # The employee's email, once we know it (so we never ask twice)
    employee_email: str

    # What the router decided for the latest message
    intents: list[str]

    # Results from the agents that ran this turn: [{"text": ..., "offer": ...}]
    agent_results: Annotated[list[dict], add_or_reset_results]

    # The reply shown to the employee at the end of the turn
    final_answer: str

    # A short message from the router itself (e.g. "No problem, I won't raise a ticket")
    router_note: str

    # Set when we couldn't answer a question and offered a ticket:
    # {"question": "...", "category": "IT" or "HR"}
    pending_offer: dict | None

    # "ticket" while we are in the middle of creating a ticket, otherwise ""
    active_flow: str

    # The ticket the ticket agent prepared, waiting for the employee to confirm:
    # {"summary", "description", "category", "priority"}
    ticket_draft: dict | None

    # What the employee wants changed in the draft (e.g. "make it high priority")
    ticket_change_request: str

    # How many times the employee asked to change the draft (to avoid endless loops)
    ticket_changes: int

    # Where to go after we have the email ("confirm_ticket" or "status_agent")
    next_after_email: str

    # How many invalid emails the employee typed in a row
    email_attempts: int

    # The message in which the employee asked about their ticket status
    status_request: str

    # The employee's tickets, while we wait for them to pick one
    found_tickets: list[dict]


class KnowledgeTask(TypedDict):
    """What the router sends to each knowledge agent (with Send)."""
    domain: str      # "IT" or "HR"
    question: str    # the question, rewritten so it makes sense on its own


# All the intents the router can choose from
Intent = Literal[
    "it_question",
    "hr_question",
    "create_ticket",
    "ticket_status",
    "decline_ticket",
    "smalltalk",
]


class RouterDecision(BaseModel):
    """The router LLM must reply in exactly this shape (structured output)."""

    intents: list[Intent] = Field(
        description="Every intent found in the employee's latest message. Usually one."
    )
    it_question: str = Field(
        description="If it_question is in intents: the IT question rewritten so it makes "
        "sense on its own (use the conversation to fill in what 'it' or 'that' means). "
        "Otherwise an empty string."
    )
    hr_question: str = Field(
        description="If hr_question is in intents: the HR, onboarding or payroll question "
        "rewritten so it makes sense on its own. Otherwise an empty string."
    )
