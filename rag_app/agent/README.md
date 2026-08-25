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
     +---------+
     | reader  |  classify state["query"]: technical or conversational
     +---------+
          |
   technical?  --- yes --> +-----------+  found chunks?  --- yes --> format_reply
          |                | retrieve  |  (webscrape_required)
          no               +-----------+       |
          |                                     | no (webscrape_required="Y")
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
         END
```

`retrieve`'s outgoing edge is conditional on `webscrape_required` (set by
`retrieve_node` itself, `"Y"` when it found zero chunks): a miss falls back
to `converse` for a web search instead of handing `format_reply` an empty
result; a hit goes straight to `format_reply` as before. `converse` doesn't
distinguish its two entry paths (reached either from `reader`'s
conversational branch or `retrieve`'s empty-result fallback) -- it always
just answers `state["query"]` using `chat_history` and, if needed, a web
search.

- **`state.py`** -- `AgentState`, the `TypedDict` threaded through every
  node. `chat_history` is `Annotated[..., add_messages]`, so a node that
  returns new messages appends to the session history instead of replacing
  it (the standard LangGraph accumulation pattern).
- **`llm.py`** -- `get_chat_model()`, the only place a provider SDK
  (`langchain_groq` / `langchain_anthropic`) is imported. Reads
  `LLM_PROVIDER` from the environment (`groq` by default, `anthropic` for
  production) so nodes never hardcode a provider.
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
  `_SOURCE_LABELS` (`rag` / `internet` / `llm`) it came from. Also appends
  this turn's human/AI messages to `chat_history`.
- **`graph.py`** -- `build_agent_graph(retriever, *, search_tool=None)`
  wires the nodes above (calling `build_retrieve_node(retriever)` and
  `build_converse_node(search_tool)`) with conditional edges after `reader`
  (technical vs. conversational) and after `retrieve` (falling back to
  `converse` when `webscrape_required="Y"`), and compiles the graph. The
  `search_tool` parameter exists so a caller (or a test) can build the graph
  with a fake search tool instead of a real `TavilySearch`.

## Observability

Every node function opens a `logfire.span(...)` around its work and emits at
least one `logfire.info(...)` *inside* that span, so `scripts/chat.py
--verbose` (or the Logfire dashboard, if `LOGFIRE_TOKEN` is set) narrates
each turn: which way `reader` routed, what `retrieve` found, whether
`converse` searched the web, and what `format_reply` sent back.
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
graph, then feeds the returned state (including `chat_history`) back into
`graph.invoke()` each turn so history carries across the session.

Requires `GROQ_API_KEY` (or `ANTHROPIC_API_KEY` with `LLM_PROVIDER=anthropic`)
and `TAVILY_API_KEY` in `.env`, plus everything `scripts/query.py` needs
(`QDRANT_URL`, `QDRANT_API_KEY`) for the retrieval path.

## Adding a node or changing the routing

Each node is a plain function `AgentState -> dict` returning only the keys
it changes -- add a new one the same way and wire it into `graph.py`. To
change what counts as "technical", edit the classification prompt in
`nodes/reader.py`; the conditional edge itself just reads `state["reader"]`.
