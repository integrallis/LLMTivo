# LLMTivo

[![MFCQI Score](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/integrallis/llmtivo/main/.github/badges/llmtivo.json)](https://github.com/integrallis/llmtivo)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Record LLM calls once, then replay them from the filesystem.

A test suite that interacts with a language model faces two poor choices: call the real model (slow,
expensive, unpredictable), or write a fake by hand (free, quick, and ultimately meaningless). A
hand-crafted fake is the worse of these, since it passes tests but does not reflect what the model
would actually return.

LLMTivo offers a third way. It records the actual responses once, commits the tape, and then replays
it on every later run.

```python
def test_the_summary(llmtivo):
    with llmtivo.http():               # OpenAI, Anthropic, Gemini, ... used directly
        assert "refund" in summarise(ticket)
```

```bash
pip install "llmtivo[pytest]"
pytest --llmtivo=record-new    # the first time: calls the model, writes the tape
pytest                         # from then on: replays it, offline and free
```

Without pytest, use a `Recorder` directly, and call `finish()` when a recording ends cleanly:

```python
from llmtivo import Recorder, FileStore, Mode

rec = Recorder(FileStore("tests/cassettes"), test_id, mode=Mode.RECORD_NEW)
response = rec.call(request, perform=lambda: real_client.invoke(request))
rec.finish()
```

## Which seam

A seam is where calls are intercepted. Which one an application needs depends on what it imports:

| The application calls | Use |
|---|---|
| LangChain, LangGraph or DeepAgents | `llmtivo.langchain()` |
| LiteLLM | `llmtivo.litellm()` |
| a provider's own SDK: OpenAI, Anthropic, Gemini, Ollama and others built on `httpx` | `llmtivo.http()` |
| Bedrock through `boto3` | `llmtivo.bedrock()` |
| anything else | `llmtivo.patch(Client, "method")` |

They can be used together. A call that passes through two of them is recorded once. Each has a form
for use without pytest, such as `patched_http(recorder)`, shown in its section below.

The LangChain and LiteLLM seams need those packages, which the `langchain` and `litellm` extras
install; `llmtivo[all]` has both, and pytest. The others use the client you already have.

## Modes

The mode answers one question: **when the tape does not have what this call needs, what happens?**
Every failure mode of a record/replay system comes down to that.

| Mode | On a miss | Use |
|---|---|---|
| `RECORD` | call the model, overwrite the tape | re-recording deliberately |
| `RECORD_NEW` | record if untaped, else replay | adding a test without re-billing the suite |
| `REPLAY` | **raise** | CI |
| `REPLAY_OR_RECORD` | call the model, append | local convenience |
| `OFF` | passthrough, record nothing | debugging against the real thing |

`REPLAY` never reaches the network. If a test quietly starts calling a paid API, that is a defect,
and a fallback that hides it is worse than a failure.

## Keying: call order, not prompt hash

An interaction is identified by its **call order within the test** — 1, 2, 3 — not by hashing the
request. This is the opposite of what an HTTP-level recorder does, and it is intentional.

Content hashing is precise but not useful in practice: change a single word in a prompt and every
cassette that includes it is invalid. Prompts are edited all the time. Order-based keying avoids
this entirely, which is the main reason to record model output rather than mock it.

The cost is that order alone cannot notice the code changed underneath the tape — reorder two calls
and each silently replays the other's answer. So every interaction also stores a **fingerprint** of
the request it was recorded for, covering everything that was asked — the model, the messages, system
prompts, tool calls and their results, tool names, response schemas — but *not* temperature, max
tokens or transport details. Whitespace is normalised, so re-wrapping a Jinja
template is not a new question.

Order **addresses** an interaction; the fingerprint **validates** it. They have to match. A response
recorded under the old prompt is not an answer to the new one, so replaying it would assert
downstream behaviour against something the current code could never elicit:

- in `REPLAY` a mismatch **raises** — CI must not pass on a stale tape
- in a recordable mode the stale interaction **and everything after it** are dropped and re-recorded

That tail matters: in an agentic loop call N+1's prompt contains call N's response, so once N is
re-answered every later recording is a reply to a branch that no longer happens.

Order brings resilience. The fingerprint brings accuracy. Neither is enough by itself.

A failure is recorded too. A 404 or a rate limit the application recovers from replays as the same
exception type, so retry and fallback logic replays with it.

Tapes recorded before fingerprints covered all of this still replay, checked the way they were
recorded. A `LegacyTapeWarning` names each one whose request says more than its fingerprint could
see; re-record it to have the rest checked.

### Concurrency

Real pipelines fan out — a thread pool over work items, an `asyncio.gather` over candidates — and
arrival order is then scheduling order. A call that was ordinal 3 while recording can be ordinal 5
while replaying, and serving position 5's answer to it would be wrong in a way nothing downstream
could detect, because every call still *has* a recording.

So order **addresses** an interaction and the fingerprint also **recovers** one that arrived out of
order: if the recording at this position answers a different question, any unconsumed recording with
this exact fingerprint is served instead. Each recording is consumed once, so two identical prompts
(best-of-N) still map to their two different responses. A prompt that appears nowhere on the tape is
a changed question and still drifts. Recording is serialised, so a fan-out cannot lose an
interaction to a torn counter.

### When a request drifts

The error says what changed, not just that something did:

```
FingerprintDrift: test_rag call #2: recorded for request …, now asked … — the prompt changed, …
  texts[0]: 'What do cats eat?' → 'What do dogs eat?'
```

### Prompts that differ on every run

A prompt that says today's date, a run id or a temporary path asks a new question each time. Name
what varies and it is left out of the fingerprint. The tape still stores the request as it was sent.

```python
from llmtivo.normalizers import ISO_DATES, PYTEST_TMP, UUIDS

@pytest.fixture(scope="session")
def llmtivo_normalizers():
    return [ISO_DATES, UUIDS, PYTEST_TMP, (r"build-\d+", "<BUILD>")]
```

A normalizer is a pattern with its replacement, or a function from request to request. Changing them
changes the fingerprints they affect, so re-record those tests.

## Storage: filesystem by default

A cassette is an artifact of the repo — carried by the same git history as the test that produced
it, [reviewable in a diff](#reading-and-looking-after-tapes), needing nothing booted. A database is a legitimate **pluggable backend** for
teams that want one (implement the `CassetteStore` protocol), but it is never a prerequisite for
running the tests.

### Format: zstd-compressed JSON Lines, lossless

`<name>.jsonl.zst` — one interaction per line, one zstd frame per append.

Measured on a real corpus of model output (26 interactions, 65 KiB of generated Kotlin and prompts):

| codec | size | ratio | compress | decompress |
|---|---|---|---|---|
| gzip -6 | 12.3 KiB | 5.3x | 1.6 ms | 0.2 ms |
| gzip -9 | 12.2 KiB | 5.4x | 2.6 ms | 0.2 ms |
| zstd -3 | 13.2 KiB | 5.0x | 0.1 ms | <0.1 ms |
| **zstd -9** | **11.9 KiB** | **5.5x** | **0.6 ms** | **<0.1 ms** |
| zstd -19 | 11.4 KiB | 5.7x | 15.5 ms | <0.1 ms |
| msgpack + zstd -3 | 13.3 KiB | 4.9x | — | — |

zstd -9 beats gzip -9 on **both** axes — smaller, ~4x faster to write, ~5x faster to read — so there
is no compression/performance trade to make. Level 19 buys 4% more for 25x the write cost, which a
suite writing thousands of interactions would feel.

msgpack was rejected: the payload is text, so binary framing saves ~5% before compression and the
compressor erases even that, while costing the ability to read a tape with `zstdcat` (or, more
comfortably, `llmtivo show`).

JSON Lines rather than one document because recording **appends**. Each interaction is its own zstd
frame, so a run that dies halfway leaves every earlier interaction intact and replayable — zstd
decodes concatenated frames as a single stream, so appending stays a plain `open(..., "ab")`.

An agent sends its whole history on every turn, so a tape that stored each request in full would
grow with the square of the conversation. Each message is stored once and referred to after that,
and embeddings that are exactly float32 are stored as such. `python benchmarks/tapes.py` measures
it; compared with storing everything in full:

| | before | after |
|---|---|---|
| 400-turn agent, uncompressed tape | 216.7 MB | 1.33 MB |
| recording it | 22.8 s | 0.54 s |
| replaying it | 7.0 s | 0.28 s |
| 500 embeddings | 6.91 MB | 3.04 MB |

A replayed response is what the model returned, apart from [secrets](#secrets). A file cut off
mid-write keeps every complete interaction, with a warning.

A custom store may also implement `replace(source, target)`, which puts a finished recording in
place in one step. Without it the lines are copied.

### Compaction

Appending per call buys crash-safety at a real cost: each interaction is its own zstd frame and
compresses independently. Measured on the same corpus, a recorded tape was 21.7 KiB appended against
12.2 KiB compacted — 44% wasted. `finish()` rewrites the tape as a single frame, atomically, and
**only after a clean finish**, so a recording that died halfway is never rewritten as if complete.
Durable while recording, compact at rest.

## pytest

```bash
pip install llmtivo[pytest]
```

The plugin registers itself, so the `llmtivo` fixture is available with no conftest entry.

```python
def test_the_build(llmtivo):
    with llmtivo.langchain():
        assert build() == expected
```

The [other seams](#which-seam) work the same way. Responses come back as the type they were: SDK objects, messages, streams.

```bash
pytest                        # replay — the default, CI-safe, costs nothing
pytest --llmtivo=record-new    # record only the tests with no tape yet
pytest --llmtivo=record        # re-record everything. costs money.
```

**A recording replaces the tape only if the test passes**, its teardown included. A run that fails,
is skipped or is interrupted leaves the committed tape exactly as it was.

To look into a failure, or to compare models when one of them gets it wrong, keep what a failed test
recorded. Replaying it then fails the same way, for free:

```bash
pytest --llmtivo=record-new --llmtivo-keep-failed=missing   # only where there is no tape yet
pytest --llmtivo=record --llmtivo-keep-failed=overwrite     # also in place of an existing tape
```

A recording is only kept if replaying it can end the same way: not when a call in it was cancelled or
timed out, which the summary then says. The summary also lists what was kept, and `llmtivo ls` and `llmtivo show` say `failed when recorded` until
a passing run re-records the tape. Provider errors count: a test that failed for want of an API key
leaves a tape of that error. `record-new` replays a kept tape like any other, so use
`--llmtivo=record` on that test to try again. Skipped and interrupted tests are never kept, nor are
those that fail in setup or teardown.

**A miss the application swallowed still fails the test.** An `except Exception` around a model call
catches a cassette miss as readily as a provider error. A test that means to provoke one says so with
`@pytest.mark.llmtivo(allow_violations=True)`.

`@pytest.mark.llmtivo("off")` overrides one test. `--llmtivo-dir` moves the tapes. Interception
patches named methods for the duration of a test and restores them unconditionally, so the application under test contains no LLMTivo code and
cannot accidentally ship it. `patch_all` puts several clients on one tape in real call order.

### Several models

List the models once, and a test that takes `llmtivo_model` runs for each, with a tape of its own:

```toml
[tool.pytest.ini_options]
llmtivo_models = ["openai/gpt-4o-mini", "anthropic/claude-haiku-4-5-20251001"]
```

```python
def test_triage(llmtivo, llmtivo_model):
    with llmtivo.litellm():
        assert triage(ticket, model=llmtivo_model).category == "billing"
```

```bash
pytest --llmtivo=record-new                          # after adding a model: records only that one
pytest --llmtivo-models=openai/gpt-4o-mini           # only this one; separate several with commas
```

The name reaches your application as you wrote it. Answers differ between models, so assert what any
good answer has in common (the category, the tool that was called, a valid schema), not its wording.
Only recording asks a model anything: replaying checks your code against what each one said then.

Taking a model off the list leaves its tapes behind for `llmtivo prune`, which refuses to run with
`--llmtivo-models`: the tapes of the models left out would look abandoned.

`--llmtivo-compare` shows how they did, also from tapes alone, which costs nothing:

```
                                 openai/gpt-4o-mini      anthropic/claude-haiku-4-5-20251001
tests/test_app.py::test_refund   FAIL                    pass
tests/test_app.py::test_triage   pass                    pass
passed                           1/2                     2/2
tokens in / out                  412 / 96                431 / 120
latency (as recorded)            1.9s                    2.4s
served by                        gpt-4o-mini-2024-07-18  -
```

A failure is only on tape if it was [kept](#pytest), so record with `--llmtivo-keep-failed` to
compare. A test without a tape shows as `no tape`, and one whose tape answers another question as
`stale tape`; neither counts for or against the model, and a note says when the totals are therefore
not over the same tests. A column adds up everything its tests called, a judge included. There is a
cost row when `llmtivo_prices` is set. It says `unknown` unless every model used has a price and every
answer says how many tokens it took; price a local model at `0 / 0`. Latency is the time the calls
took when they were recorded, added up, and for a stream includes the time it took to read.
`--llmtivo-compare-json=FILE` writes it all as JSON.

For models that concern one test only, `@pytest.mark.parametrize("model", [...])` does the same. It
also works on `llmtivo_model` itself, in place of the list; `--llmtivo-models` then leaves out any that it
does not name.

### The summary

```
------------------- llmtivo: mode=replay dir=tests/cassettes -------------------
142 replayed, 0 recorded, 1 test with unplayed recordings
  tests/test_agent.py::test_plan: 4 unplayed
tokens on tape: 11.2k in / 944 out (claude-haiku-4-5, gpt-4o-mini)
```

"Unplayed" means a test passed without reaching everything on its tape: the code makes fewer calls
than it did. `--llmtivo-strict` makes that a failure, and
`@pytest.mark.llmtivo(allow_unplayed=True)` exempts one test. Totals are right under `pytest-xdist`.

`gpt-4o-mini` is an alias, and the release behind it can change while the name stays the same.
Re-recording says so when the provider names another one than last time, whether or not the test
still passes:

```
gpt-4o-mini was served by gpt-4o-mini-2024-07-18, now gpt-4o-mini-2025-01-31: tests/test_agent.py::test_plan
```

`llmtivo ls` and `llmtivo show` name the release too when it is not simply the model asked for. This
is read from the recorded answers. Where a provider names no release, or a library in between only
repeats the name it was given (LangChain's text-completion models do), LLMTivo cannot tell and says
nothing.

Tokens are what the providers reported when the tapes were recorded. To see what they are worth,
say what you pay, in dollars per million tokens in and out. LLMTivo ships no prices:

```toml
[tool.pytest.ini_options]
llmtivo_strict = true
llmtivo_prices = ["gpt-4o-mini = 0.15 / 0.60"]
```

## Reading and looking after tapes

```bash
llmtivo ls                  # every tape: calls, size, age, models
llmtivo show TAPE           # one tape, as a readable transcript
llmtivo diff OLD NEW        # what changed between two recordings
llmtivo scan                # look for secrets; exits 1 if there are any
llmtivo migrate             # rewrite old tapes in the current, smaller format
llmtivo prune [--yes]       # list, or delete, tapes whose test no longer exists
```

Directories default to `tests/cassettes`. `scan` knows the secrets in the current environment, and
says where one is without printing it. `prune` collects the whole suite to learn which tests exist,
and refuses if anything narrowed that or failed to import.

Tapes are compressed, so git shows them as binary until told how to read them. Commit this
`.gitattributes`, and have each reviewer run the second line once:

```
*.jsonl.zst binary diff=llmtivo
```

```bash
git config diff.llmtivo.textconv "llmtivo show"
```

`git diff` and `git log -p` then show transcripts. GitHub's web view does not run it.

## LiteLLM: one seam, every provider

```bash
pip install llmtivo[litellm]
```

```python
from llmtivo.litellm import patched_litellm

with patched_litellm(recorder):
    run_the_thing_under_test()
```

The alternative is an adapter per provider — OpenAI, Anthropic, Gemini, Ollama, Groq — and a
maintenance obligation with each. LiteLLM already normalises 100+ providers, so patching its entry
points covers them all from one place and a provider it adds arrives for free. Both sync and async
are covered, plus LangChain's `ChatLiteLLM`, because an application built on LangChain never calls
`litellm.completion` directly and patching only the latter would silently record nothing.

Covered: `completion`, `embedding`, `responses`, `text_completion`, `rerank` and `moderation` with
their async forms, and `anthropic_messages`, which is async only. Images, speech and transcription
are not recorded. A function imported by name (`from litellm import completion`) is found in the module holding it.

Sync and async are both handled — an awaited call records the **awaited value**, never the coroutine
object, and `stream=True` records its chunks. Both layers are patched: `ChatLiteLLM.invoke` calls
`litellm.completion` underneath, and the inner call is recognised as part of the outer one, so each
is recorded once.

If neither package is importable it **raises** rather than no-opping: a silent no-op looks exactly
like a test whose calls were recorded, which is the failure this library exists to prevent.

## Provider SDKs used directly

```python
from llmtivo.http import patched_http

with patched_http(recorder):
    OpenAI().responses.create(model="gpt-4o-mini", input="...")
```

OpenAI, Anthropic, Google and most others send through `httpx` or its continuation, `httpx2`. Both
are patched at one public method, `Client.send`, and the SDK parses the replayed bytes itself, so
typed responses, streaming helpers and typed errors work as they do live.

Only requests that ask a model something are recorded, recognised by their path and body, on any
host. Everything else goes through. `patched_http(recorder, hosts=["gpu-box:8000"])` also records
everything sent to the hosts it names.

### Bedrock

```python
from llmtivo.bedrock import patched_bedrock

with patched_bedrock(recorder):
    boto3.client("bedrock-runtime").converse(modelId=..., messages=[...])
```

`boto3` has its own HTTP stack, so it has its own seam. Replaying needs no AWS credentials. Other AWS
services are left alone. `aioboto3` is not covered.

Refused calls have been recorded from AWS itself. Successful ones have so far been tested with the
real `boto3` client against hand-built responses, not yet against AWS.

## LangChain, LangGraph and DeepAgents: also one seam

```bash
pip install llmtivo[langchain]
```

```python
from llmtivo.langchain import patched_langchain

with patched_langchain(recorder):
    run_the_graph()
```

Three frameworks, one seam. Neither LangGraph nor DeepAgents has a model-call surface of its own — a
graph node calls a chat model, and DeepAgents is a graph over LangGraph — so every path bottoms out
in `BaseChatModel`. No provider package overrides its public entry points: `ChatAnthropic` and
`ChatOpenAI` implement `_generate`/`_stream` and inherit `invoke`/`ainvoke`/`stream`/`astream`
unchanged. Patching the base class therefore covers every provider at once, including one whose
package does not exist yet, and covers models constructed *inside* the code under test — the normal
case for a graph that builds its own nodes, and something a per-instance wrapper cannot reach.

Text-completion models (`BaseLLM`) are covered the same way.

**Pick this seam, not the LiteLLM one, if your app imports `ChatAnthropic` or `ChatOpenAI`.** Those
talk to the provider SDK directly and never enter LiteLLM, so the LiteLLM seam would record nothing —
and the silence would look exactly like a test with no model calls. Which seam an application needs
is a question about its imports, not its dependencies.

Streaming is recorded chunk by chunk. `stream()` returns a *generator*, and a generator is not a
response: recording its return value puts a generator object on the tape and replays something that
yields nothing. The chunks are what happened, so the chunks are what is recorded — yielded through as
they arrive, so a streamed test still observes streaming rather than one late burst. A consumer that
breaks out early records only what it consumed; the tape is an account of the run.

A replayed call still goes through LangChain's own `invoke` or `stream`, on a copy of the model that
answers from the tape. So callbacks fire, usage is counted, and LangGraph's `stream_mode="messages"`
streams the tokens it streamed when recording. Tool and retriever callbacks are not replayed.

Responses replay as the **same type** they were. A cassette is JSON, and the default serialiser turns
an unknown object into its `repr` — without translation a replayed `AIMessage` arrives as a string
and the next line, `response.content` or `response.tool_calls`, raises `AttributeError`. Messages are
dumped to plain dicts on the way in and rebuilt on the way out, `tool_calls` included, so an agentic
loop takes the branch it recorded.

### Tool calls, both meanings

A model asking for a tool and a tool actually running are two different events, and both are on the
tape.

The **request** is part of the message: `tool_calls` survive the round trip intact, so an agentic
loop replays the branch it recorded rather than one where the model suddenly stopped calling tools.

The **execution** is not a model call at all — the framework runs the function, and nothing about
that reaches a chat-model seam. It is recorded anyway, because a tool that hits an API is billed and
non-deterministic on every replay, and its result feeds the next prompt: a drifting tool invalidates
the tape of a model that behaved identically. Replaying serves the recorded result **without running
the tool**, so side effects happen once, when recording.

Some tools are only their side effect: one that writes a file has to write it on replay too. Name
those in `local_tools`, as in `patched_langchain(recorder, local_tools=["write_file"])`, and they run
every time. Model calls made *inside* a local tool are still recorded and replayed.

A tool execution is addressed by the tool's name and the arguments it was given, both fingerprinted —
different arguments are a different question, and the recorded answer is not served for them.

`BaseTool.run`/`arun` are deliberately left alone: `invoke` calls `run` underneath, so intercepting
both layers would record every tool call twice.

Verified end to end through a real agent — one tape, in real order:

```
tape: [(1, 'model:scripted'), (2, 'lookup'), (3, 'model:scripted')]
replay -> 3 replayed, tool ran again: NO, run reproduced identically
```

### Embeddings

A retrieval pipeline's model calls are mostly *not* chat calls. `OpenAIEmbeddings` is an
`Embeddings`, not a `BaseChatModel`, so a chat-model seam misses it and a replayed RAG run keeps
calling out — billed, non-deterministic, and silent, because the chat calls all replay and only the
retrieval reaches the network. `patched_langchain` covers both.

The base class is not the seam here: every concrete implementation *overrides* `embed_query` and
friends, where `ChatAnthropic` inherits `invoke`. So the subclass tree is walked and each
implementation patched, and only methods a class defines itself — an inherited one is covered once,
at the parent.

Walking the tree is not enough on its own, either. Providers are imported lazily on purpose —
`from langchain_openai import OpenAIEmbeddings` inside the function that embeds, so importing the
module needs no key — which means the class does not exist when the patch goes in. Subclass
*creation* is hooked for the duration too, so a class imported later is patched as it appears.

`embed_query` calls `embed_documents` underneath, and both are things an application calls directly,
so both are intercepted and nesting is guarded: the outermost intercepted call records, the inner
one passes through. That is general, not a per-library rule — it covers any layered API without
having to know each library's internal delegation and re-check it every release.

### Retrievers and rerankers

A retriever may search a hosted index and a reranker is usually a paid call, so both are recorded,
with their documents. Replaying needs neither the index nor the service.

One that is cheap and local can run for real on every replay, with whatever it calls underneath still
recorded. Name it by class or class name:
`patched_langchain(recorder, local_retrievers=["BM25Retriever"])`. For a tape made by 0.1, which did
not record them, they all run for real.

## The network guard

`REPLAY` raises on a miss **at the seam**. That covers every client LLMTivo was pointed at, and
nothing else. A model call that goes *around* the seam — a provider SDK no seam covers, an embedding
client nobody patched, an HTTP call inside an agent's tool — reaches the real network from a suite
reporting itself as replaying. It is billed, it is non-deterministic, and it looks exactly like a
pass.

So replaying blocks outbound connections, and the block names the host it stopped:

```
network is blocked — api.openai.com was contacted while replaying. Some call is not going
through LLMTivo, so it would hit the real API and be billed.
```

This follows from the mode rather than a flag — an opt-in guard is one nobody sets. `record-new` on a
test that has a tape is a replay, and is guarded like one. Connecting and name resolution are
patched, never `socket.socket` itself, so local services keep working: a suite legitimately talks to
a database or a fixture server, and blocking those would turn a guard against surprise *spending*
into a guard against testing. Loopback and Unix sockets are always allowed;
`--llmtivo-allowed-hosts` adds more, by name or address.

It covers asyncio and uvloop. It cannot see a client with its own network stack (gRPC, or anything in
Rust or Go), a subprocess, or a connection that was already open.

## Secrets

Cassettes get committed, so anything secret that reaches one is leaked permanently by git history.
Filtering runs **on the way in** rather than being somebody's review responsibility, in two passes,
because one is not enough:

- **By key** — `api_key`, `authorization`, `token` and friends are dropped, along with transport
  objects that would not serialise anyway.
- **By value** — key-name filtering does nothing for a credential interpolated into a prompt, a
  system message or a URL, which is just *text* in `messages`. Every value in the environment under
  a credential-like name (`*_API_KEY`, `*_TOKEN`, `*_SECRET*`, `*_PASSWORD`, `*_PAT` and so on), and
  every password inside a connection URL, is substituted with `<REDACTED>` wherever it appears: in
  requests, responses, bytes, errors, and streams that split it across chunks. No configuration needed to be
  right on the first run — the run that records the tape you commit.

Anything else that should not be committed, such as personal data, is yours to name. Override the
`llmtivo_redact` fixture with a function that rewrites each string before it is stored. Requests are
fingerprinted as rewritten, so it must leave its own output unchanged:

```python
@pytest.fixture(scope="session")
def llmtivo_redact():
    return lambda text: EMAIL.sub("<email>", text)
```

## Layout

| Module | Responsibility |
|---|---|
| `store` | where tapes live — `FileStore` (default), `MemoryStore`, or your own |
| `cassette` | one tape per test; interaction records |
| `keys` | request fingerprinting |
| `keys_v1` | the fingerprint of tapes made before 0.2, frozen |
| `normalizers` | leaves out of a fingerprint what differs on every run |
| `differences` | says what changed between two requests |
| `codec` | responses to JSON and back, as the type they were |
| `shelf` | stores each message of a tape once |
| `storable` | a request as it goes on the tape |
| `memo` | remembers work already done on a message |
| `errors` | recorded failures, raised again on replay |
| `redact` | keeps secrets off the tape |
| `nesting` | tells a call made *inside* another recorded call from one made after it |
| `modes` | the modes and what each promises on a miss |
| `recorder` | the way in: one call answered from tape or performed, testable without patching |
| `playback` | which recording answers a call; misses and drift |
| `taking` | writes a live call to the tape, however it ended |
| `replies` | what a recorded answer looks like to the caller |
| `intercept` | the seam that puts a recorder in front of a real client |
| `guard` | blocks outbound connections while replaying |
| `http` | the seam for provider SDKs built on `httpx` |
| `wire` | which HTTP requests ask a model something, and their bodies |
| `bedrock` | the seam for Bedrock through `boto3` |
| `litellm` | the LiteLLM integration — every provider from one patch |
| `langchain` | the LangChain / LangGraph / DeepAgents integration: models, tools, embeddings, retrieval |
| `langchain_replay` | replays a model call through LangChain itself, callbacks included |
| `plugin` | the pytest integration |
| `reporting`, `usage` | the run summary, and the tokens in it |
| `cli`, `transcript` | the `llmtivo` command, and a tape as text |
| `pruning` | finds tapes whose test no longer exists |

## Integration tests, recorded with LLMTivo itself

`tests/integration/` calls **real** providers — OpenAI, Anthropic, Gemini, DeepSeek, Tavily, Ollama,
a Hugging Face reranker, AWS (refusals only) and a live MCP server over stdio — and the tapes are
committed. They replay in CI with **no keys and no network**.

```bash
pytest tests/integration                    # replay: free, offline, no keys
pytest tests/integration --llmtivo=record   # re-record. costs money, needs keys in .env
```

Recording everything also needs Ollama and a reranker running locally. Add `-m "not local_server"` to
leave those tests out.

A replay checks this library against what a provider really sent. It cannot notice that the provider
has changed since, so `.github/workflows/dependencies.yml` replays the suite on the newest release of
every dependency each week and, where the repository has provider keys, records it again.

They found two defects that every fake had hidden:

- **The LiteLLM seam replayed a string.** `litellm.completion` returns a `ModelResponse` object; a
  cassette is JSON, so `default=str` wrote its repr and replay handed back text. The caller's next
  line, `response["choices"][0]["message"]["content"]`, raised `TypeError: string indices must be
  integers`. Every test using a fake `litellm` returned a plain dict and passed happily.
- **Structured content drifted on replay.** Anthropic returns content as a *list of blocks*, and
  the fingerprint canonicalised those with `str()` — the Python repr, whose dict key order is
  insertion order. After a JSON round trip the keys came back in a different order, so a
  multi-turn agent run drifted at the turn quoting a previous structured response: the model
  behaved identically and the tape was thrown away anyway.

Both are pinned by unit tests now, but neither was reachable without calling the real thing.

## Quality gate

This project holds itself to the bar it would demand of generated code: **MFCQI >= 0.75**, enforced
in `make quality-check` and in CI, with the badge regenerated on every push to main.

```bash
make mfcqi         # the gate — fails the build below MFCQI_MIN (default 0.75)
make mfcqi-badge   # regenerate .github/badges/llmtivo.json
make quality-check # format + lint + types + tests + the MFCQI gate
```
