# graph.py
#
# Connects the nodes from nodes.py into one LangGraph graph.
#
#   START -> router -+-> kb_agent (IT) --+
#                    +-> kb_agent (HR) --+   (in parallel, with Send)
#                    +-> smalltalk ------+--> responder -> END
#                    +-> ticket_agent -> [ensure_email] -> confirm_ticket --+
#                    +-> status_agent -> [ensure_email] -> [choose_ticket] -+
#
# Most nodes decide the next node themselves (they return a Command with goto),
# so we only add the fixed edges here. "destinations" just tells LangGraph
# where a node CAN go, so the graph can be drawn correctly.
#
# The checkpointer saves the state after every step. This is what lets us:
#   - remember the conversation and the email between turns (per thread_id)
#   - pause with interrupt() and continue later with Command(resume=...)

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from kestreldesk.agents import nodes
from kestreldesk.agents.state import DeskState, KnowledgeTask


def build_graph(checkpointer=None):
    """Build and compile the KestrelDesk graph."""
    builder = StateGraph(DeskState)

    builder.add_node(
        "router", nodes.router,
        destinations=("kb_agent", "smalltalk", "ticket_agent", "status_agent", "responder"),
    )
    # kb_agent gets its own small input (domain + question) from Send(), not the whole state
    builder.add_node("kb_agent", nodes.kb_agent, input_schema=KnowledgeTask)
    builder.add_node("smalltalk", nodes.smalltalk)
    builder.add_node(
        "ticket_agent", nodes.ticket_agent,
        destinations=("ensure_email", "confirm_ticket", "responder"),
    )
    builder.add_node(
        "ensure_email", nodes.ensure_email,
        destinations=("ensure_email", "confirm_ticket", "status_agent", "responder"),
    )
    builder.add_node(
        "confirm_ticket", nodes.confirm_ticket,
        destinations=("ticket_agent", "ensure_email", "responder"),
    )
    builder.add_node(
        "status_agent", nodes.status_agent,
        destinations=("ensure_email", "choose_ticket", "responder"),
    )
    builder.add_node("choose_ticket", nodes.choose_ticket, destinations=("responder",))
    builder.add_node("responder", nodes.responder)

    builder.add_edge(START, "router")
    builder.add_edge("kb_agent", "responder")
    builder.add_edge("smalltalk", "responder")
    builder.add_edge("responder", END)

    if checkpointer is None:
        checkpointer = MemorySaver()

    return builder.compile(checkpointer=checkpointer)
