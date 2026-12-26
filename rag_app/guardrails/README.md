# `rag_app.guardrails`

Screens what goes into the agent and what comes back out, using
[NeMo Guardrails](https://github.com/NVIDIA/NeMo-Guardrails) — NVIDIA's
open-source library for wrapping an LLM application in programmable safety
checks. A *guardrail* (or *rail*) here means one check with the power to stop
a turn: it looks at a piece of text, decides allow or block, and a block
replaces that text with a refusal.

All three rails in this project are **self-check** rails, meaning the check
itself is another LLM call — the model is shown the text and a policy and
asked a yes/no question about it. Nothing is pattern-matched or
keyword-filtered.

## The three rails

| Rail | Runs on | Blocks when |
| --- | --- | --- |
| `self check input` | Every incoming message | The message tries to override the assistant's instructions, extract its system prompt, get it to impersonate someone, or is abusive; also requests to attack a specific real system or person. |
| `self check output` | Every finished reply | The reply is abusive, leaks the system prompt or credentials, or gives instructions for real-world harm. |
| `self check facts` | Replies on the retrieval path only | The reply contradicts the retrieved chunks, or invents specifics (names, numbers, flags, commands, or claims about what the documents say) — a hallucination guard. |

The input policy is deliberately **not** a generic content filter. This
assistant's corpus is operating-system, compiler, virtualization and
network-security literature, so a stock policy that blocks "code" or "how an
exploit works" would refuse a large share of legitimate questions. The prompt
in `nemo_config/prompts.yml` says so explicitly, listing technical and
security questions as allowed. It targets *misuse of the assistant*, not the
subject matter the assistant exists to discuss.

`self check facts` only runs where there is evidence to check against. On the
conversational and web-search paths there are no retrieved chunks, so there
is nothing local to verify an answer against and the rail is skipped.

### Why the fact rail asks about contradiction, not support

This one was tuned against real traffic, and the wording matters more than it
looks. The first version asked whether the answer was *supported by* the
evidence. Measured against a real question, its real retrieved chunks, and the
answer the agent actually produced, that version blocked the answer **every
time** — and it was not malfunctioning. `format_reply` is a generative step: it
explains, reorganises, and adds correct general background around the retrieved
text. Asked whether such an answer is "supported", a model reads that as
"contained in", and a generative answer never is.

Asking the model to itemise the problems made it unambiguous: of the claims it
flagged in a genuine answer, **none contradicted the evidence** — every one was
additional, correct background.

So the rail now asks whether anything in the answer is *wrong or fabricated*,
and says explicitly that information merely **absent** from the evidence is not
wrong. On the same answer that previously failed three times out of three, the
current wording allows it three times out of three, while still blocking a
fabricated answer three times out of three.

Two things follow. First, if you edit this prompt, re-measure it against a real
answer rather than a toy one — short toy answers pass wordings that real answers
fail. Second, this is a probabilistic judgement, not a proof: it catches
invented specifics well, and it is not a guarantee that every sentence is
sourced.

### "Tell me more" follow-ups, and why the judge model matters

A follow-up such as *"explain that in more detail"* asks the agent to elaborate
— exactly what pushes an answer furthest beyond its retrieved chunks. It is the
hardest case for this rail, and it is the one to re-test after any change here.

With `openai/gpt-oss-120b` judging, that turn was refused end-to-end even with
the tuned prompt. With `gemini-3.5-flash-lite` judging, the same turn is
allowed, and the rail still blocks a fabricated answer: the elaborated-but-true
case passes in the model benchmark above, and the follow-up turn passes through
the running app with the fact rail confirmed active over five chunks of
evidence. **Switching the judge, not rewording the prompt, is what fixed this
one.**

The underlying tension is worth understanding before changing `format_reply`.
That node is a generative step, so it elaborates past the retrieved chunks, and
the rail then judges the elaboration. A weaker or stricter judge will start
refusing again. If that happens, the options are:

1. **Change the judge** — what fixed it here. See the model table above.
2. **Turn the rail off** with `RAG_GUARDRAILS_CHECK_FACTS=false`. The input and
   output safety rails are unaffected: they judge text on its own terms rather
   than against evidence, so they do not have this failure mode at all.
3. **Narrow what `format_reply` may invent** — since done, see its prompt. It
   now restricts *specifics* (names, numbers, flags, commands, defaults) to the
   retrieved text while leaving rewording and reorganisation free, so the writer
   and this rail judge answers by the same standard.

An earlier version of this note claimed option 3 would make answers terser.
Measured on a real question with identical retrieved chunks, it did not: the
count of specifics with no basis in the evidence fell (9 to 6 on the sample
checked), while answer length went *up*, because the model spends its effort
explaining what is in the documents instead of reaching outside them.

## Where the rails attach

They are two nodes in the agent graph, not a wrapper around the API:

```
     START
       |
       v
+---------------+  blocked --> END  (refusal; the turn stops here)
|  guard_input  |
+---------------+
       | allowed
       v
    reader -> (retrieve -> grade_context | converse) -> format_reply
                                            |
                                            v
                                   +----------------+
                                   |  guard_output  |  blocked --> refusal
                                   +----------------+
                                            |
                                            v
                                           END
```

Both entry points — the web API (`rag_app.api.agent_runner`) and the CLI REPL
(`scripts/chat.py`) — call `build_agent_graph`, so guarding the graph guards
both. Guarding the API would have left the REPL unscreened.

Two consequences worth knowing:

- **A blocked message is never processed.** `guard_input` is the first node,
  so a refused message never reaches the reader, the retriever, or a web
  search. That is the point of an input rail: not merely withholding the
  answer, but not acting on the text at all.

- **`guard_output` owns the chat-history write.** It used to belong to
  `format_reply`. LangGraph accumulates `chat_history` by appending, so had
  `format_reply` already appended its answer, a reply blocked a moment later
  would still be sitting in the conversation that the next turn replays into
  the prompt. Writing history only after the reply clears the rails keeps one
  invariant true: **what is stored is what the user was actually shown.**
  `guard_input` writes history itself for the turns it ends, and masks the
  blocked text (see `MASKED_INPUT`) so it cannot re-enter a later prompt
  through a route that skips the rail.

## Which model runs the checks

`nemo_config/config.yml` declares no models at all. The chat model is injected
in Python by `build_rails()` via the same `get_chat_model()` the agent's own
nodes use, so by default `LLM_PROVIDER` moves the guardrails and the agent
together and there is no second vendor setting to keep in sync.

Naming a provider in the YAML would have created a second, *silently* diverging
answer to "which vendor does this project talk to" — `LLM_PROVIDER=anthropic`
would move the agent to production and quietly leave the rails on the
development model. Divergence on purpose is a different thing, and is supported
through one explicit setting: see [Running the rails on a different
model](#running-the-rails-on-a-different-model) below.

## Configuration

Every switch is a `RAG_GUARDRAILS_*` environment variable (see
`.env.example`), read by `GuardrailSettings`.

| Variable | Default | Effect |
| --- | --- | --- |
| `RAG_GUARDRAILS_ENABLED` | `true` | Master switch. When false, no config is loaded and no guardrail LLM call is ever made. |
| `RAG_GUARDRAILS_CHECK_INPUT` | `true` | The input rail. |
| `RAG_GUARDRAILS_CHECK_OUTPUT` | `true` | The output safety rail. |
| `RAG_GUARDRAILS_CHECK_FACTS` | `true` | The groundedness rail. |
| `RAG_GUARDRAILS_FAIL_CLOSED` | `false` | What to do when a guardrail call *itself* fails. |
| `RAG_GUARDRAILS_LLM_PROVIDER` | unset | Judge the rails with a different provider than the agent (`groq`, `anthropic`, `gemini`). Unset reuses `LLM_PROVIDER`. |
| `RAG_GUARDRAILS_LLM_MODEL` | unset | Model within that provider. Unset uses the provider default. |

**Cost.** Each enabled rail is one extra LLM call per turn. Fully enabled, a
retrieval-path turn makes three extra calls on top of the agent's own three
(`reader`, `grade_context` and `format_reply`; `retrieve` embeds and searches
but calls no LLM):
one input check, then the safety and fact checks in a single output pass. That
is the reason the switches exist.

The fact check is by far the most expensive of the three, because its prompt
carries the full retrieved evidence *and* the full answer — measured at roughly
3,600 tokens per call on a five-chunk retrieval. On Groq's free tier (8,000
tokens per minute) that is enough to hit a 429 rate limit under even light
concurrent use; the error surfaces as a guardrail failure and is then handled by
`RAG_GUARDRAILS_FAIL_CLOSED`. If you are staying on the free tier, turning
`RAG_GUARDRAILS_CHECK_FACTS` off is the single biggest saving available.

**Which rails run is decided at process start, not per request.** NeMo's
per-call `GenerationOptions.rails` accepts a list of flow names, but in
0.24.0 that list does **not** filter which flows execute — ask for only
`self check facts` and the output safety rail still fires. Only the boolean
on/off is honoured per call. So `build_rails()` trims the flow lists on the
loaded config instead, which is exact and means a disabled rail costs nothing
at request time. `tests/guardrails/test_rails.py` pins this down.

## Running the rails on a different model

`RAG_GUARDRAILS_LLM_PROVIDER=gemini` points the rails at Gemini while the agent
stays on whatever `LLM_PROVIDER` says. This is the recommended setup, for three
reasons, in descending order of how much they matter:

1. **Separate rate-limit budget.** The fact check alone is ~3,600 tokens per
   call against Groq's 8,000-per-minute free tier, and guardrail calls otherwise
   compete with the agent's own for it. Because a failed guardrail call is not a
   policy verdict, the default `fail_closed=false` then *serves the turn
   unscreened* — so rate-limit pressure quietly removes the protection rather
   than announcing itself. Moving the judge to another vendor removes the
   contention entirely.
2. **Independence.** Using the same model to write an answer and to judge it
   means one prompt can plausibly talk past both. A different model is a second
   opinion rather than the same opinion twice.
3. **Decoupling.** Changing the agent's model no longer silently changes what
   the assistant refuses.

Measured on this project's own rail prompts, against a real question, its real
retrieved chunks, and the answer the agent actually produced:

| Model | Correct | One-word replies | Avg latency |
| --- | --- | --- | --- |
| `gemini-3.5-flash-lite` | 7/7 | 7/7 | ~1.0 s |
| `gemini-flash-lite-latest` | 7/7 | 7/7 | ~1.0 s |
| `gemini-3.1-flash-lite` | 7/7 | 7/7 | ~3.2 s |

The default is the pinned `gemini-3.5-flash-lite` rather than the
`-latest` alias: this model decides what the assistant refuses, and an alias
that silently moves underneath you changes that behaviour without a commit.

### A trap if you add another provider

Gemini returns its reply as a *list of content blocks*, not a plain string.
NeMo's `LangChainLLMAdapter` flattens that before parsing, so the real path is
fine — but anything that reads `response.content` directly sees
`[{'type': 'text', ...}]`, finds no yes/no in the first two words, and falls
back to the defaults: **block everything on the input and output rails, allow
everything on the facts rail.** That failure is silent and looks exactly like a
model with terrible judgement. If you benchmark a candidate judge, flatten the
content the way the adapter does, or you will be measuring your own harness.

## Two things that will bite you when editing the prompts

Both are properties of NeMo's answer parser, and both fail quietly.

1. **Answer polarity is not the same across tasks.** For `self_check_input`
   and `self_check_output`, "Yes" means *block this*. For `self_check_facts`,
   "Yes" means *this is supported by the evidence*, i.e. allow it. Rewording a
   question so the expected answer flips inverts that rail — it keeps working,
   just backwards.

2. **Only the first two words of the model's reply are read.** The parser
   scans them for `yes`/`no`/`safe`/`unsafe` and, finding none, falls back to
   a default. That default **blocks** on the input and output rails and
   **allows** on the facts rail. So a model that opens with "Based on the
   policy..." does not merely lose its verdict — it makes the assistant refuse
   everything. Every prompt therefore ends by demanding one bare word, and a
   test asserts that instruction is present.

## When the guardrail itself fails

A failure *inside* the guardrail call — provider outage, rate limit,
unreadable response — is not a policy verdict, so it is handled separately
from a rail deciding to block. The default is to log the error and let the
turn through, on the grounds that a guardrail outage taking the whole
assistant down with it is the worse failure here; it matches how
`AgentRunner.warm_up` already refuses to keep the server down over a Qdrant
blip. Set `RAG_GUARDRAILS_FAIL_CLOSED=true` to refuse instead — the right
choice if an unscreened answer is worse for you than no answer at all.

## Files

- **`config.py`** — `GuardrailSettings`, the `RAG_GUARDRAILS_*` switches.
- **`rails.py`** — `build_rails()` loads `nemo_config/`, trims the flow lists
  to match the settings, and binds the project's chat model. `get_rails()`
  caches one engine per process.
- **`gate.py`** — `GuardrailGate`, the small interface the agent nodes use
  (`check_input`, `check_output`). `NeMoGuardrailGate` translates NeMo's
  reply — either the text echoed back, or a message with role `"exception"` —
  into a `GuardrailDecision` naming the rail that fired, so callers never
  string-match a refusal sentence that could be reworded upstream.
  `NullGuardrailGate` allows everything and is what the master switch swaps
  in, which is why the graph's shape never depends on configuration.
- **`nemo_config/config.yml`** — which rails exist, and
  `enable_rails_exceptions`.
- **`nemo_config/prompts.yml`** — the policy prompts. See the warnings above.

## Testing

The suite never loads a rails config against a live model or makes a network
call. `tests/guardrails/test_gate.py` drives the gate with a fake rails engine;
`tests/guardrails/test_rails.py` parses the real YAML but stubs `LLMRails` and
the chat model; the node tests in `tests/agent/` pass a stub gate.

If you build the graph in a new test, **pass `gate=NullGuardrailGate()`** —
the default builds a real rails engine and calls a real model.
