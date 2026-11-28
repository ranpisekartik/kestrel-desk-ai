# chat.py
#
# The easy way for an app (CLI or Streamlit) to talk to the graph.
#
#     session = new_session()
#     reply = send_message(session, "How do I reset my password?")
#     print(reply)
#
# A session remembers:
#   - thread_id: the conversation's id in the checkpointer (one per chat)
#   - waiting:   True when the graph is paused with interrupt() and the next
#                message is the answer to its question (email, "yes", which ticket)

import logging
import uuid

from langchain_core.messages import HumanMessage
from langgraph.types import Command

from kestreldesk.agents.graph import build_graph

logger = logging.getLogger("kestreldesk.chat")

# Very long messages are cut to this length
MAX_INPUT_LENGTH = 2000

# The graph is built once and shared by all sessions (each session has its own thread_id)
loaded_graph = None


def get_graph():
    """Build the graph (only the first time) and return it."""
    global loaded_graph
    if loaded_graph is None:
        loaded_graph = build_graph()
    return loaded_graph


def new_session():
    """Start a new conversation."""
    return {"thread_id": uuid.uuid4().hex, "waiting": False}


def send_message(session, text):
    """Send one message from the employee and return KestrelDesk's reply (text)."""
    if text is None or text.strip() == "":
        return "Please type a message, for example \"How do I reset my password?\""

    text = text.strip()
    if len(text) > MAX_INPUT_LENGTH:
        text = text[:MAX_INPUT_LENGTH]

    graph = get_graph()
    config = {"configurable": {"thread_id": session["thread_id"]}}

    try:
        if session["waiting"]:
            # The graph asked a question (interrupt). This message is the answer.
            result = graph.invoke(Command(resume=text), config)
        else:
            result = graph.invoke({"messages": [HumanMessage(content=text)]}, config)
    except Exception:
        logger.exception("The graph failed")
        session["waiting"] = False
        return (
            "Sorry, something went wrong on my side. Please try again. "
            "If it's urgent, call the IT Service Desk on ext. 2020."
        )

    # Did the graph pause to ask the employee something?
    interrupts = result.get("__interrupt__")
    if interrupts:
        session["waiting"] = True
        question = interrupts[0].value
        if isinstance(question, dict):
            return question.get("message", "")
        return str(question)

    session["waiting"] = False
    answer = result.get("final_answer", "")
    if answer == "":
        answer = "Sorry, I couldn't come up with a reply. Could you rephrase that?"
    return answer
