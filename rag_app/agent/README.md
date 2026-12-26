# `rag_app.agent`

A LangGraph agent that decides, per user message, whether to answer from the
knowledge base built by `rag_app.ingestion`/`rag_app.retrieval`, or to have a
conversation (with a web search when needed). This is where answer
generation -- an LLM turning collected context into a reply -- happens; the
rest of `rag_app` only gets data as far as embeddings and search results.

## Flow

```
        START
          |
          v
  +---------------+  blocked --> END  (refusal; nothing else runs)
  |  guard_input  |
  +---------------+
          | allowed
          v
     +---------+
     | reader  |  classify state["query"]: technical or conversational
     +---------+
          |
   technical?  --- yes --> +-----------+     +---------------+
          |                | retrieve  | --> | grade_context |
          no               +-----------+     +---------------+
          |                                     |          |
          |                    can the corpus answer it?   |
          |                       yes |          | no      |
          |                           v          v         |
          |                    format_reply    (webscrape_required="Y")
          v                                     v
     +-----------+  <----------------------------
     | converse  |  chat_history + LLM (+ web search tool) -> info, source
     +-----------+
          |
          v
  +---------------+
  | format_reply  |  LLM turns info into the final reply,
  +---------------+  tagged with where it came from
          |
          v
  +----------------+  blocked --> reply replaced with a refusal
  |  guard_output  |  screens the reply, then writes the turn
  +----------------+  into chat_history
          |
          v
         END
```

The graph is bracketed by the two guardrail nodes from
`rag_app.guardrails` -- see that package's README for what they check and
how to switch rails off. They are wired here rather than around the graph
because both the web API and `scripts/chat.py` call `build_agent_graph`, so
guarding the graph guards both.

The edge out of `grade_context` is conditional on `webscrape_required`, which
two nodes can set to `"Y"`, for the two different ways the corpus can fail to
answer a question:

- **`retrieve_node`** sets it when it found *zero* chunks.
- **`grade_context`** sets it when it found chunks that do not answer the
  question. Dense search always returns its nearest neighbours, and the score
  threshold only removes the plainly unrelated -- a chunk can clear it and
  still not contain what was asked. Without this second signal that turn went
  straight to `format_reply`, which correctly said the documents did not cover
  the question, and there the turn ended: a web search was available and never
  attempted.

Either way the turn falls back to `converse` for a web search instead of
handing `format_reply` something it cannot answer from. A sufficient
retrieval goes straight to `format_reply` as before.

Separately, `_route_after_reader` sends the turn to `converse` whenever the
reader set `wants_web_search`, whatever the classification. The reader labels
by where an answer *could* live, which is a different question from where the
user asked it to look: "search the internet and tell me how CronJobs work" is
textbook technical, and before this it was answered from the corpus without
ever searching. `converse` doesn't
distinguish its two entry paths (reached either from `reader`'s
conversational branch or `retrieve`'s empty-result fallback) -- it always
just answers `state["query"]` using `chat_history` and, if needed, a web
search.

- **`state.py`** -- `AgentState`, the `TypedDict` threaded through every
  node. `chat_history` is `Annotated[..., add_messages]`, so a node that
  returns new messages appends to the session history instead of replacing
  it (the standard LangGraph accumulation pattern).
- **`llm.py`** -- `get_chat_model()`, the only place a provider SDK
  (`langchain_groq` / `langchain_anthropic` / `langchain_google_genai`) is
  imported. Reads `LLM_PROVIDER` from the environment (`groq` by default,
  `anthropic` for production, or `gemini`) so nodes never hardcode a provider.
- **`streaming.py`** -- `stream_and_log` runs the graph a step at a time, and
  `record_node_state` attaches each node's state to its Logfire span.
- **`nodes/reader.py`** -- one structured-output LLM call that does two
  things: rewrites `query` into `standalone_query`, a self-contained
  version with pronouns/references resolved using `chat_history` (e.g.
  "explain that in more detail" -> "explain cache coherence in more
  detail"; unchanged if the query already stands on its own), then
  classifies the standalone form into `"technical"` (answerable from the
  ingested corpus) or `"conversational"` (chat, opinions, or general/current
  questions). Without this, a follow-up's retrieval and routing would both
  be decided from the bare pronoun-laden sentence, with no idea what it
  refers to.
- **`nodes/retrieve.py`** -- `build_retrieve_node(retriever)` binds a
  `rag_app.retrieval.base.Retriever` (dense today) into a node function, so
  the graph depends on the Protocol rather than a concrete retriever.
  Searches with `standalone_query` (falling back to `query` if absent) so a
  follow-up searches for what it actually means, not its literal wording.
  Writes `documents` (raw `RetrievedChunk`s), `info` (chunks rendered as text),
  `source="rag"`, and `webscrape_required` (`"Y"` if it found zero chunks,
  else `"N"`) -- the signal the conditional edge after `retrieve` uses to
  fall back to a web search. "Zero chunks" depends on the retriever's own
  `score_threshold` -- dense search otherwise always returns its nearest
  neighbors, relevant or not, so without a threshold this fallback would
  almost never fire. `scripts/chat.py --min-score` sets it (default `0.6`,
  calibrated against `rag_documents` -- see that script for the numbers).
- **`nodes/converse.py`** -- `build_converse_node(search_tool=None)` binds a
  web search tool (defaults to `langchain_tavily.TavilySearch`, same DI
  pattern as `build_retrieve_node`) into a node that answers using
  `chat_history` plus an LLM bound to that tool. Allows at most one search:
  if the model calls the tool, the final answer is generated from a *fresh*
  message list (original history + a system message summarizing the search
  results) rather than by continuing the tool-call trace -- some Groq models
  (e.g. `openai/gpt-oss-120b`) otherwise keep re-invoking the tool even with
  tools unbound or `tool_choice="none"`, since they still see an open
  tool-call trajectory to continue. Sets `source` to `"internet"` if it
  searched, `"llm"` if it answered from the model alone. Reached either when
  `reader` classifies a query as conversational, or when `retrieve` finds
  nothing (`webscrape_required="Y"`) -- `converse` itself doesn't
  distinguish the two entry paths.
- **`nodes/format_reply.py`** -- the generation step: an LLM turns `info`
  into the reply shown to the user, and the reply is suffixed with which of
  `_SOURCE_LABELS` (`rag` / `internet` / `llm`) it came from. Its prompt
  restricts *specifics* -- names, numbers, flags, commands, defaults -- to
  what `info` actually contains, while leaving rewording and reorganisation
  free; "use ONLY the collected information" on its own did not hold, and the
  node was measured introducing real-but-unretrieved details a reader could
  not distinguish from the corpus. On partial coverage it answers the covered
  part and names the gap rather than filling it. It does *not* write
  `chat_history` -- that is `guard_output`'s job, because the reply still has
  an output rail to clear.
- **`nodes/grade_context.py`** -- one structured-output LLM call asking
  whether the retrieved chunks can answer the question at all. On "no" it
  sets `webscrape_required="Y"` *and clears `documents`*, so chunks that did
  not answer the question are neither shown to the user as sources nor handed
  to the fact-check rail as evidence for an answer they did not produce. It
  costs one extra call on the retrieval path (~0.8s measured) and caps the
  evidence it reads at `MAX_EVIDENCE_CHARS`; it is the first thing to drop if
  that path needs to get faster.
- **`nodes/guard_input.py`** -- `build_guard_input_node(gate)` screens
  `query` before anything else runs. On a block it ends the turn with a
  refusal and stores a masked placeholder instead of the blocked text, so
  that text cannot re-enter a later turn's prompt through the history (a
  route that would skip the rail, since the rail only sees the *current*
  message).
- **`nodes/guard_output.py`** -- `build_guard_output_node(gate)` screens the
  finished reply, and on the retrieval path also checks it against the
  chunks in `documents`. It then writes this turn into `chat_history`.
  Moving that write here is what keeps a blocked reply out of the
  conversation the next turn replays: `add_messages` appends, so an answer
  appended by `format_reply` would survive its own rejection. The node runs
  unconditionally -- with a no-op gate when guardrails are off -- because
  that history write must always happen.
- **`graph.py`** -- `build_agent_graph(retriever, *, search_tool=None,
  gate=None)` wires the nodes above (calling `build_retrieve_node(retriever)`,
  `build_converse_node(search_tool)` and the two guard-node factories) with
  conditional edges after `guard_input` (blocked vs. allowed), after `reader`
  (technical vs. conversational) and after `grade_context` (falling back to
  `converse` when `webscrape_required="Y"`), and compiles the graph. The
  `search_tool` and `gate` parameters exist so a caller (or a test) can build
  the graph with a fake search tool or a stub gate instead of a real
  `TavilySearch` or a real rails config. **Tests that build the graph should
  pass `gate=NullGuardrailGate()`** -- the default builds a real rails engine
  and calls a real model.

## Observability

Every node function opens a `logfire.span(...)` around its work and emits at
least one `logfire.info(...)` *inside* that span, so `scripts/chat.py
--verbose` (or the Logfire dashboard, if `LOGFIRE_TOKEN` is set) narrates
each turn: whether the guardrails allowed the message, which way `reader`
routed, what `retrieve` found, whether `converse` searched the web, what
`format_reply` sent back, and whether an output rail blocked it.
`scripts/check_logfire.py` enforces this statically (via AST, no LLM calls)
on the functions listed in its `REQUIRED_NODE_FUNCTIONS` -- it fails if a
node has no span, no info log, or an info log left dangling outside its
span (the exact mistake it was written to catch). It runs as a pre-commit
hook alongside `check_docs.py`; add a new node to that list in the same
change that adds the node.

## Running it

```bash
python scripts/chat.py
python scripts/chat.py --collection rag_documents --verbose
```

`scripts/chat.py` is a REPL: it builds one `DenseRetriever` and one compiled
graph, then runs each turn through `stream_and_log` (see `streaming.py`),
feeding the returned state (including `chat_history`) back in so history
carries across the session. `stream_and_log` streams the graph a step at a
time instead of calling `graph.invoke()`, logging the state after each step
to Logfire (`graph: state now has ...` lines, shown on the console with
`--verbose`); the value it returns is the same end state `.invoke()` gives.

Requires `GROQ_API_KEY` (or `ANTHROPIC_API_KEY` with `LLM_PROVIDER=anthropic`)
and `TAVILY_API_KEY` in `.env`, plus everything `scripts/query.py` needs
(`QDRANT_URL`, `QDRANT_API_KEY`) for the retrieval path.

## Adding a node or changing the routing

Each node is a plain function `AgentState -> dict` returning only the keys
it changes -- add a new one the same way and wire it into `graph.py`. To
change what counts as "technical", edit the classification prompt in
`nodes/reader.py`; the conditional edge itself just reads `state["reader"]`.
