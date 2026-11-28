# llm.py
#
# Helpers that call the chat model through LangChain.
#
# Every call has:
#   - retries:  ChatOpenAI retries failed requests by itself (max_retries=2)
#   - fallback: if the main model still fails, we try the fallback model once
# If both fail, the error is raised and the node shows a polite message.

from langchain_openai import ChatOpenAI

from kestreldesk.config import get_settings


def make_chat_model(model_name):
    """Create a ChatOpenAI model with our settings."""
    settings = get_settings()
    return ChatOpenAI(
        model=model_name,
        api_key=settings.openai_api_key,
        temperature=0,
        max_retries=2,
        timeout=30,
    )


def ask_for_structured_output(schema, messages):
    """
    Ask the model to reply in the shape of a Pydantic class (e.g. RouterDecision).
    Returns an object of that class.
    """
    settings = get_settings()
    try:
        model = make_chat_model(settings.llm_model).with_structured_output(schema, method="function_calling")
        return model.invoke(messages)
    except Exception:
        model = make_chat_model(settings.fallback_llm_model).with_structured_output(schema, method="function_calling")
        return model.invoke(messages)


def ask_with_tools(tools, messages):
    """
    Ask the model a question while it is allowed to call the given tools.
    Returns an AIMessage; if the model wants to use a tool, message.tool_calls is not empty.
    """
    settings = get_settings()
    try:
        model = make_chat_model(settings.llm_model).bind_tools(tools)
        return model.invoke(messages)
    except Exception:
        model = make_chat_model(settings.fallback_llm_model).bind_tools(tools)
        return model.invoke(messages)


def ask_for_text(messages):
    """Ask the model for a normal text reply. Returns the text."""
    settings = get_settings()
    try:
        reply = make_chat_model(settings.llm_model).invoke(messages)
    except Exception:
        reply = make_chat_model(settings.fallback_llm_model).invoke(messages)
    return str(reply.content)
