# tools.py
#
# The tool the ticket agent (an LLM) can call.
#
# IMPORTANT: calling this tool does NOT create a Jira ticket.
# When the LLM calls it, our graph takes the arguments as a DRAFT,
# asks the employee to confirm (confirm_ticket node, with interrupt()),
# and only then calls jira_client.create_ticket().
#
# Notice there is no "email" argument: the LLM can't invent an email.
# The email comes from the graph state, after the employee typed it.

from typing import Literal

from langchain_core.tools import tool


@tool
def create_support_ticket(
    summary: str,
    description: str,
    category: Literal["IT", "HR"],
    priority: Literal["Low", "Medium", "High", "Critical"],
) -> str:
    """Prepare a support ticket for the employee's problem. The employee will be asked to confirm before it is created.

    Args:
        summary: a short one-line title, for example "Monitor flickering for two days"
        description: a few sentences summarising the problem and what the employee already said or tried
        category: "IT" for laptops, accounts, software, network, email and other technical issues; "HR" for leave, pay, benefits, policies and other people topics
        priority: "Critical" if the employee can't work at all or it affects many people, "High" if it blocks important work, "Medium" for most problems, "Low" for small questions or requests
    """
    # Never actually run: the graph reads the arguments from the tool call instead.
    return "Draft received. The employee will be asked to confirm."


TICKET_TOOLS = [create_support_ticket]
