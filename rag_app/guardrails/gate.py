"""The interface the agent uses to ask "may this text through?".

The graph's guard nodes depend on the `GuardrailGate` Protocol rather than
on NeMo Guardrails directly -- the same dependency-injection pattern
`build_retrieve_node(retriever)` and `build_converse_node(search_tool)`
already use. That keeps the node tests offline: they pass a stub gate
instead of loading a rails config and calling an LLM.

`NeMoGuardrailGate` translates between two vocabularies. NeMo answers a
check by either echoing the text back or replacing it with a message whose
role is `"exception"`; this module turns that into a `GuardrailDecision`
naming the rail that fired, so callers never string-match a refusal
sentence that could be reworded upstream.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import logfire

from rag_app.guardrails.config import GuardrailSettings
from rag_app.guardrails.rails import get_rails

# What the user is told when a rail stops a turn, keyed by the exception
# type NeMo reports. Deliberately plain: the person asking is usually not
# the person the rail exists to stop, so these state the outcome and leave
# it there rather than lecturing about policy.
_REFUSALS: dict[str, str] = {
    "InputRailException": "I can't help with that request.",
    "OutputRailException": "I'm not able to share that answer.",
    "FactCheckRailException": (
        "I couldn't confirm that answer against the source documents, so I'd "
        "rather not give it. Try rephrasing your question, or ask about "
        "something else in the knowledge base."
    ),
}

_FALLBACK_REFUSAL = "I'm not able to answer that."


@dataclass(frozen=True, slots=True)
class GuardrailDecision:
    """The verdict on one piece of text.

    `rail` and `message` are only populated when `allowed` is False: `rail`
    is the NeMo exception type that fired (for logging), and `message` is
    what to show the user in place of the blocked text.
    """

    allowed: bool
    rail: str | None = None
    message: str | None = None


ALLOWED = GuardrailDecision(allowed=True)


class GuardrailGate(Protocol):
    """Something that can screen a user message and a generated reply."""

    def check_input(self, query: str) -> GuardrailDecision:
        """Screen an incoming user message before the agent acts on it."""

    def check_output(
        self, *, query: str, reply: str, evidence: Sequence[str] = ()
    ) -> GuardrailDecision:
        """Screen a finished reply, optionally against the evidence behind it."""


class NullGuardrailGate:
    """A gate that allows everything, used when guardrails are switched off.

    Exists so the graph shape never depends on configuration: the guard
    nodes are always present and always run, and turning guardrails off
    swaps in this object rather than rewiring edges. The output node also
    owns the chat-history write (see `guard_output.py`), which makes its
    unconditional presence load-bearing, not merely tidy.
    """

    def check_input(self, query: str) -> GuardrailDecision:
        """Allow any message."""

        return ALLOWED

    def check_output(
        self, *, query: str, reply: str, evidence: Sequence[str] = ()
    ) -> GuardrailDecision:
        """Allow any reply."""

        return ALLOWED


class NeMoGuardrailGate:
    """Runs the NeMo Guardrails self-check rails over one turn's text.

    Blocking is synchronous and costs one LLM call per rail, so a fully
    enabled turn on the retrieval path makes two guardrail calls on top of
    the agent's own. `GuardrailSettings` is what trims that down.
    """

    def __init__(
        self,
        settings: GuardrailSettings | None = None,
        rails_factory: Callable[[], Any] | None = None,
    ) -> None:
        """Store configuration and defer building the rails engine.

        `rails_factory` is a zero-argument callable returning an `LLMRails`;
        it defaults to the cached process-wide engine. Tests inject a fake
        so no rails config is parsed and no LLM is constructed.
        """

        self._settings = settings or GuardrailSettings()
        self._rails_factory = rails_factory if rails_factory is not None else get_rails
        self._rails: Any | None = None

    def _get_rails(self) -> Any:
        """Return the rails engine, building it on first use."""

        if self._rails is None:
            self._rails = self._rails_factory()
        return self._rails

    def _run(
        self, messages: list[dict[str, Any]], *, run_input: bool, run_output: bool
    ) -> GuardrailDecision:
        """Invoke the rails and translate the result into a decision.

        A failure inside the guardrail call itself -- the LLM provider being
        down, a rate limit, a malformed response -- is not a policy verdict,
        so it is handled separately from a rail deciding to block. The
        default is to log loudly and let the turn through, because a
        guardrail outage taking the whole assistant down with it is the
        worse failure for this deployment. Set
        `RAG_GUARDRAILS_FAIL_CLOSED=true` to invert that.
        """

        from nemoguardrails.rails.llm.options import (
            GenerationOptions,
            GenerationRailsOptions,
        )

        options = GenerationOptions(
            rails=GenerationRailsOptions(
                input=run_input,
                output=run_output,
                dialog=False,
                retrieval=False,
            )
        )

        try:
            result = self._get_rails().generate(messages=messages, options=options)
        except Exception as exc:
            logfire.error("guardrails: check failed, {error}", error=str(exc))
            if self._settings.fail_closed:
                return GuardrailDecision(
                    allowed=False,
                    rail="GuardrailUnavailable",
                    message=_FALLBACK_REFUSAL,
                )
            return ALLOWED

        for message in result.response or []:
            if message.get("role") != "exception":
                continue
            content = message.get("content") or {}
            rail = str(content.get("type", "GuardrailException"))
            return GuardrailDecision(
                allowed=False,
                rail=rail,
                message=_REFUSALS.get(rail, _FALLBACK_REFUSAL),
            )

        return ALLOWED

    def check_input(self, query: str) -> GuardrailDecision:
        """Screen an incoming user message before the agent acts on it."""

        if not (self._settings.enabled and self._settings.check_input):
            return ALLOWED

        return self._run(
            [{"role": "user", "content": query}], run_input=True, run_output=False
        )

    def check_output(
        self, *, query: str, reply: str, evidence: Sequence[str] = ()
    ) -> GuardrailDecision:
        """Screen a finished reply, optionally against the evidence behind it.

        `evidence` is the text of the chunks the answer was built from. The
        fact-check rail is skipped without it -- on the conversational and
        web-search paths there is nothing local to check the answer against,
        and NeMo treats missing evidence as "supported" anyway.
        """

        if not self._settings.enabled:
            return ALLOWED

        check_facts = bool(evidence) and self._settings.check_facts
        if not (self._settings.check_output or check_facts):
            return ALLOWED

        messages: list[dict[str, Any]] = []
        if check_facts:
            # `check_facts` gates NeMo's `self check facts` subflow, which is
            # a no-op unless this context variable is set for the turn.
            messages.append(
                {
                    "role": "context",
                    "content": {
                        "relevant_chunks": list(evidence),
                        "check_facts": True,
                    },
                }
            )
        messages.append({"role": "user", "content": query})
        messages.append({"role": "assistant", "content": reply})

        return self._run(messages, run_input=False, run_output=True)


def build_gate(settings: GuardrailSettings | None = None) -> GuardrailGate:
    """Return the gate this process should use, honouring the master switch."""

    settings = settings or GuardrailSettings()
    if not settings.enabled:
        logfire.info("guardrails: disabled by configuration")
        return NullGuardrailGate()
    return NeMoGuardrailGate(settings)
