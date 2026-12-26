"""Grade-context node: do the retrieved chunks actually answer the question?

Sits between `retrieve` and `format_reply`, and exists because "found
something" and "found the answer" are not the same thing. Dense search always
returns its nearest neighbours; the score threshold removes the truly
unrelated, but a chunk can clear it while still not containing what was
asked. Before this node, that case went straight to `format_reply`, which
correctly reported that the documents did not cover the question -- and the
turn ended there, with a web search available but never attempted.

So this is the second of the two ways `webscrape_required` becomes "Y". The
first is retrieval coming back empty; this is retrieval coming back useless.
Both hand the turn to `converse`, which can search the web.

The cost is one extra LLM call on the retrieval path. It is a deliberately
cheap one -- a yes/no judgement with a hard cap on the evidence it is shown
-- but it is not free, and it is the first thing to drop if the retrieval
path needs to get faster.
"""

from __future__ import annotations

import logfire
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from rag_app.agent.llm import get_chat_model
from rag_app.agent.state import AgentState
from rag_app.agent.streaming import record_node_state

# How much retrieved text to show the grader, in characters. Deciding whether
# the material is on-topic does not need every chunk in full, and the whole
# point of this node is to stay cheap relative to the answer it guards.
MAX_EVIDENCE_CHARS = 4000

_SYSTEM_PROMPT = (
    "You decide whether some retrieved documentation is enough to answer a "
    "question, so a system can fall back to a web search when it is not.\n\n"
    "Answer sufficient=true if the excerpts contain the substance of an "
    "answer, even partially, and even if the wording differs from the "
    "question.\n\n"
    "Answer sufficient=false if the excerpts are merely on the same broad "
    "topic without addressing what was actually asked -- for example, the "
    "question asks about one specific setting and the excerpts only discuss "
    "neighbouring ones.\n\n"
    "Judge only coverage. Do not answer the question, and do not use "
    "anything you know beyond the excerpts."
)


class _Grade(BaseModel):
    """Structured output for the sufficiency judgement."""

    sufficient: bool = Field(
        description="True if the excerpts can answer the question, even partly."
    )


def grade_context_node(state: AgentState) -> dict[str, object]:
    """Judge whether `documents` answer the question; ask for a web search if not."""

    documents = state.get("documents") or []
    question = state.get("standalone_query") or state["query"]

    # Nothing to grade: retrieve_node already set webscrape_required="Y" for
    # the empty case, and re-deciding it here would only risk contradicting
    # it. Returning no keys leaves that decision standing.
    if not documents:
        return {}

    evidence = "\n\n".join(
        f"[{chunk.rank}] (source: {chunk.source_name})\n{chunk.text}"
        for chunk in documents
    )[:MAX_EVIDENCE_CHARS]

    model = get_chat_model().with_structured_output(_Grade)

    with logfire.span("agent.grade_context") as span:
        grade: _Grade = model.invoke(
            [
                SystemMessage(_SYSTEM_PROMPT),
                HumanMessage(f"Question: {question}\n\nExcerpts:\n{evidence}"),
            ]
        )
        span.set_attribute("sufficient", grade.sufficient)
        span.set_attribute("chunk_count", len(documents))
        logfire.info(
            "grade_context: {chunk_count} chunk(s) judged {verdict} for {question}",
            chunk_count=len(documents),
            verdict="sufficient" if grade.sufficient else "insufficient",
            question=question,
        )

        if grade.sufficient:
            update: dict[str, object] = {"context_sufficient": True}
        else:
            # Hand the turn to converse for a web search, and drop the
            # retrieved chunks: they did not answer the question, so keeping
            # them would put unrelated text in front of the fact-check rail
            # and show the user sources the answer was not built from.
            update = {
                "context_sufficient": False,
                "webscrape_required": "Y",
                "documents": [],
            }
        record_node_state(span, state, update)

    return update
