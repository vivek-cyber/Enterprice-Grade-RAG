"""Tests for the converse node's tool-hop loop (LLM and search tool are fakes)."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

from rag_app.agent.nodes.converse import build_converse_node


class FakeToolCallModel:
    """Chat-model stand-in that replays a fixed sequence of responses."""

    def __init__(self, responses: list[AIMessage]) -> None:
        """Store the canned responses and set up empty call tracking."""

        self._responses = list(responses)
        self.invoke_calls: list[list] = []

    def bind_tools(self, tools: list) -> "FakeToolCallModel":
        """Return self -- tests don't distinguish bound vs. unbound calls."""

        return self

    def invoke(self, messages: list) -> AIMessage:
        """Record the call and return the next canned response."""

        self.invoke_calls.append(list(messages))
        return self._responses.pop(0)


class FakeSearchTool:
    """Search tool stand-in returning a fixed result."""

    def __init__(self, result: str = "fake search result") -> None:
        """Store the canned result and set up empty call tracking."""

        self.result = result
        self.calls: list[dict] = []

    def invoke(self, args: dict) -> str:
        """Record the call's arguments and return the canned result."""

        self.calls.append(args)
        return self.result


class ConverseNodeTests(unittest.TestCase):
    def test_answers_without_searching_when_model_has_no_tool_call(self) -> None:
        model = FakeToolCallModel([AIMessage(content="hi there")])
        tool = FakeSearchTool()
        node = build_converse_node(tool)

        with patch("rag_app.agent.nodes.converse.get_chat_model", return_value=model):
            update = node({"query": "hello", "chat_history": []})

        self.assertEqual("hi there", update["info"])
        self.assertEqual("llm", update["source"])
        self.assertEqual([], tool.calls)

    def test_searches_then_answers_when_model_requests_a_tool_call(self) -> None:
        tool_call_response = AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "tavily_search",
                    "args": {"query": "weather today"},
                    "id": "call1",
                }
            ],
        )
        final_response = AIMessage(content="It's sunny.")
        model = FakeToolCallModel([tool_call_response, final_response])
        tool = FakeSearchTool(result="sunny, 25C")
        node = build_converse_node(tool)

        with patch("rag_app.agent.nodes.converse.get_chat_model", return_value=model):
            update = node({"query": "what's the weather today", "chat_history": []})

        self.assertEqual("It's sunny.", update["info"])
        self.assertEqual("internet", update["source"])
        self.assertEqual([{"query": "weather today"}], tool.calls)

    def test_includes_chat_history_in_messages_sent_to_model(self) -> None:
        model = FakeToolCallModel([AIMessage(content="ok")])
        node = build_converse_node(FakeSearchTool())
        history = [HumanMessage("earlier question"), AIMessage("earlier answer")]

        with patch("rag_app.agent.nodes.converse.get_chat_model", return_value=model):
            node({"query": "follow up", "chat_history": history})

        sent = model.invoke_calls[0]
        self.assertIn(history[0], sent)
        self.assertIn(history[1], sent)


if __name__ == "__main__":
    unittest.main()
