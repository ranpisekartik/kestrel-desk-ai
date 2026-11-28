# This folder holds the LangGraph multi-agent system:
#   state.py   - what the graph remembers during a conversation
#   llm.py     - helpers that call the chat model (with retry and fallback)
#   tools.py   - the tool the ticket agent can call
#   helpers.py - small text helpers (find an email, yes/no, pick a ticket ...)
#   nodes.py   - one function per step of the graph (router, agents, responder)
#   graph.py   - connects the nodes into a graph
#   chat.py    - the easy way for an app to talk to the graph
