"""Converse node: chats using session history, with an optional web search hop."""

from __future__ import annotations

from collections.abc import Callable

import logfire
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import BaseTool
from langchain_tavily import TavilySearch

from rag_app.agent.llm import get_chat_model
from rag_app.agent.state import AgentState
from rag_app.agent.streaming import record_node_state

_SYSTEM_PROMPT = (
    "You are a helpful assistant having a conversation with the user. Use "
    "the conversation history for context. If the question needs current or "
    "factual information you don't already know, call the web search tool "
    "before answering."
)


def build_converse_node(
    search_tool: BaseTool | None = None,
) -> Callable[[AgentState], dict[str, object]]:
    """Bind a web search tool into a converse node function.

    search_tool defaults to a Tavily search tool, constructed once here
    rather than per-turn. Accepting it as a parameter -- same DI pattern as
    build_retrieve_node's retriever -- lets tests pass a fake instead of
    needing a real TAVILY_API_KEY.
    """

    tool = search_tool if search_tool is not None else TavilySearch(max_results=5)

    def converse_node(state: AgentState) -> dict[str, object]:
        """Answer a conversational query using chat history and, if needed, web search."""

        model = get_chat_model()
        model_with_tools = model.bind_tools([tool])

        base_messages: list[BaseMessage] = [
            SystemMessage(_SYSTEM_PROMPT),
            *state.get("chat_history", []),
            HumanMessage(state["query"]),
        ]

        with logfire.span("agent.converse", query=state["query"]) as span:
            response = model_with_tools.invoke(base_messages)
            searched = bool(response.tool_calls)

            if searched:
                search_results = []
                for call in response.tool_calls:
                    logfire.info(
                        "converse: web search -- {tool_name}({args})",
                        tool_name=call["name"],
                        args=call["args"],
                    )
                    search_results.append(str(tool.invoke(call["args"])))

                # Answer from a *fresh* message list rather than continuing
                # the tool-call trace (appending the AIMessage(tool_calls=...)
                # and ToolMessage, then re-invoking). Some Groq models (e.g.
                # openai/gpt-oss-120b) keep re-invoking the tool otherwise --
                # even with tools unbound entirely, or bound with
                # tool_choice="none" -- because they still see an open
                # tool-call trajectory to continue and Groq rejects the
                # mismatch rather than coercing to text. A fresh list with
                # no assistant tool_calls in it has no such trajectory.
                response = model.invoke(
                    [
                        *base_messages,
                        SystemMessage(
                            "Web search results:\n\n"
                            + "\n\n".join(search_results)
                            + "\n\nAnswer the user's question using only "
                            "these results."
                        ),
                    ]
                )

            span.set_attribute("used_web_search", searched)
            logfire.info(
                "converse: answered {query} from {source}",
                query=state["query"],
                source="internet" if searched else "llm",
            )
            update = {
                "info": response.content,
                "source": "internet" if searched else "llm",
            }
            record_node_state(span, state, update)

        return update

    return converse_node
