"""Narrate the agent graph's state to Logfire.

Two things live here:

* `stream_and_log` -- what the web API (`rag_app.api.agent_runner`) and the
  CLI REPL (`scripts/chat.py`) call in place of `graph.invoke(...)`. It
  streams the graph a step at a time, dropping a lightweight
  `graph: step N` breadcrumb after each one, then returns the final state --
  exactly what `.invoke()` would have returned.

* `record_node_state` -- called by every node in `rag_app.agent.nodes` at
  the end of its own `logfire.span(...)` block, to attach the state that
  node produced (its input merged with what it returns) as the span's
  `state` attribute. This is where the *complete* per-stage state lives:
  open a node span in the Logfire trace and its `state` attribute is the
  whole `AgentState` as that node left it, rendered as an expandable tree.
"""

from __future__ import annotations

from collections.abc import Mapping

import logfire
from langgraph.graph.state import CompiledStateGraph

from rag_app.agent.state import AgentState


def stream_and_log(graph: CompiledStateGraph, inputs: AgentState) -> AgentState:
    """Stream `graph` from `inputs`, log a breadcrumb per step, return the end state.

    `stream_mode="values"` yields the whole merged state after every
    super-step (the first item is the input state), so the last value
    yielded is the same dict `graph.invoke(inputs)` would have returned. An
    empty stream (which should not happen) gives back an empty state,
    mirroring what `.invoke()` would leave a caller with.

    The breadcrumb is deliberately small -- step number, the sorted key
    list, and the scalar routing fields. The full state at each stage is on
    the node spans (see `record_node_state`), not duplicated here.
    """

    state: AgentState = {}
    for step, chunk in enumerate(graph.stream(inputs, stream_mode="values")):
        state = chunk
        logfire.info(
            "graph: step {step} ({keys})",
            step=step,
            keys=sorted(chunk),
            reader=chunk.get("reader"),
            source=chunk.get("source"),
            wants_web_search=chunk.get("wants_web_search"),
            webscrape_required=chunk.get("webscrape_required"),
            context_sufficient=chunk.get("context_sufficient"),
            doc_count=len(chunk.get("documents") or []),
            guardrail_block=chunk.get("guardrail_block"),
            has_reply=bool(chunk.get("reply")),
        )
    return state


def record_node_state(
    span: logfire.LogfireSpan,
    state: Mapping[str, object],
    result: Mapping[str, object],
) -> None:
    """Attach the state a node produced to that node's own span.

    `state` (the node's input) merged with `result` (what the node returns),
    flattened by `_plain`, written as the span's `state` attribute -- Logfire
    renders it as a tree. Reducer keys such as `chat_history` show the node's
    own writes here, not LangGraph's post-merge accumulation (for that, read
    the `graph: step N` breadcrumbs, which carry the threaded-forward state).
    """

    span.set_attribute("state", _plain({**state, **result}))


def _plain(state: Mapping[str, object]) -> dict[str, object]:
    """Return `state` as plain JSON-serializable data for logging in full.

    `documents` (RetrievedChunk dataclasses) and `chat_history` (LangChain
    message objects) are flattened to lists of dicts; every other key is a
    str/bool/None already and passes through untouched. Fields are read with
    `getattr(..., None)` so an unexpected element can never make this
    observability helper raise inside a live request.
    """

    out: dict[str, object] = dict(state)

    documents = state.get("documents")
    if documents is not None:
        out["documents"] = [
            {
                "chunk_id": getattr(chunk, "chunk_id", None),
                "rank": getattr(chunk, "rank", None),
                "score": getattr(chunk, "score", None),
                "source_name": getattr(chunk, "source_name", None),
                "source_path": getattr(chunk, "source_path", None),
                "text": getattr(chunk, "text", None),
            }
            for chunk in documents
        ]

    history = state.get("chat_history")
    if history is not None:
        out["chat_history"] = [
            {
                "role": getattr(message, "type", None),
                "content": getattr(message, "content", None),
            }
            for message in history
        ]

    return out
