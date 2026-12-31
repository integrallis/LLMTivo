# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.0] - 2026-12-31

### Upgrading

- Tapes of 0.2.0 replay in this version, and tapes of this version in 0.2.0.
- Tests marked `xdist_group` and recorded under `--dist=loadgroup` need their tapes recorded again.
  Those were named after the group too, so no other way of running the tests found them. `llmtivo
  prune` lists the old ones.

### Added

- `--llmtivo-compare` prints how the models of `llmtivo_model` tests compare: results, tokens, cost
  and recorded latency. `--llmtivo-compare-json=FILE` writes the same as JSON. (#47)
- The `llmtivo_model` fixture runs a test once for each model in the `llmtivo_models` setting, each
  with its own tape. `--llmtivo-models` runs some of them. (#46)
- `--llmtivo-keep-failed=missing` or `=overwrite` keeps what a failed test recorded, so that it can
  be read and replayed. The tape says so, and `llmtivo ls` and `show` with it. (#45)
- `llmtivo ls` and `show` name the release that answered when it is not the model that was asked for,
  and re-recording says when another one answers than before. Existing tapes have this too. (#44)

### Changed

- The test summary also counts streams a test left open, and calls made while its fixtures are torn
  down.

### Fixed

- A test has the same tape with `pytest-xdist`'s `--dist=loadgroup` as without.

## [0.2.0] - 2026-12-13

### Upgrading

- **Existing tapes still replay.** New recordings use a newer format that older versions of llmtivo
  do not understand, and this version refuses tapes from a future one by name.
- **Some tests that passed may now fail**, because they were passing without being answered: a
  cassette miss or blocked network call the application swallowed now fails the test. Use
  `@pytest.mark.llmtivo(allow_violations=True)` where that is intended.
- A re-recorded tape gets a new file name ending in a short hash. The old file is still read until
  then, and a warning says when it can be deleted.
- `Cassette.get` and `Cassette.truncate_from` are gone; use `load` and `rewrite`.
- LangChain retrievers and rerankers are now recorded. Tapes from 0.1 replay as they did. Name the
  ones that should keep running in `local_retrievers`.

### Added

- `llmtivo.http()`: provider SDKs used directly (OpenAI, Anthropic, Gemini, Ollama and others built
  on `httpx` or `httpx2`), streaming included. (#26)
- `llmtivo.bedrock()`: Bedrock through `boto3`. (#27)
- LiteLLM's `responses`, `text_completion`, `rerank` and `moderation`, sync and async, its
  `anthropic_messages`, and functions imported by name. (#28)
- LangChain retrievers, rerankers and text-completion models. (#33)
- Normalizers, for prompts that differ on every run: the `llmtivo_normalizers` fixture, with `UUIDS`,
  `ISO_DATES` and `PYTEST_TMP` ready made. (#30)
- A drift error says what changed in the request. (#30)
- The `llmtivo` command: `ls`, `show`, `diff`, `scan`, `migrate` and `prune`. With it, `git diff` can
  show tapes. (#31)
- The test summary counts what was replayed, recorded, drifted and left unplayed, and the tokens on
  tape, also under `pytest-xdist`. `--llmtivo-strict` fails tests that leave recordings unplayed, and
  `llmtivo_prices` adds cost. (#32)
- Python 3.14 is supported and tested, as are the lowest dependency versions declared. A weekly job
  tests the newest. (#29)
- `llmtivo.langchain()` and `llmtivo.litellm()` on the pytest fixture, and `codec=` on `patch`,
  `patch_all` and `call`.
- The `llmtivo_redact` fixture, to rewrite text before it is stored.
- `Recorder.violations`, `LegacyTapeWarning`, `UnrecordableResponse`, `UnsupportedTape` and
  `ReplayedError`.

### Changed

- A tape stores each message once, so its size and the time to record and replay it grow with the
  conversation rather than its square. A 400-turn agent went from 216.7 MB to 1.33 MB uncompressed,
  and from 22.8 s to 0.54 s to record. (#23, #25)
- Embeddings that are exactly float32 are stored as such, in less than half the space. (#24)
- Refreshed the development lockfile, clearing known advisories in `aiohttp`, `PyJWT` and others.
  Thanks to @Eric-Kambire for the report. (#36)

### Fixed

- Await async local tools during replay so their side effects run and callers receive the result.
  (#7)
- Tapes carry a format and fingerprint version, so fingerprints can improve without breaking them.
  (#1)
- Concurrent async calls are each recorded, rather than all but the first being lost. (#2)
- A stream that delegates to `invoke` is recorded once, and calls made between its chunks are
  recorded. (#3)
- LiteLLM embedding inputs and positional arguments are part of the fingerprint. (#4)
- So are system prompts, tool calls and results, response schemas, Gemini contents and per-call model
  overrides. (#5)
- `prompt | model` chains fed from LangGraph state replay: message ids are not part of the question.
  (#6)
- A model call inside a local tool is served from the tape on replay instead of going live. (#8)
- `patch` replays the type the client returned, and records calls that return a stream. (#9)
- Tool results that are documents, pydantic models, dataclasses, tuples or bytes keep their types.
  (#10)
- Leaving a patch restores inherited, static and class methods exactly. (#11)
- LiteLLM `stream=True` records and replays. (#12)
- Direct `litellm` calls are recorded when `langchain-litellm` is installed. (#13)
- The network guard is on whenever a run is replaying, `record-new` included. (#14)
- It allows hosts by name, allows Unix sockets, names the host it stopped, covers uvloop, and nests.
  (#15)
- A miss swallowed by the application fails the test. (#16)
- A failed or interrupted recording, or a failed teardown, no longer deletes or truncates the
  committed tape. (#17)
- A run healed by `replay-or-record` leaves a tape that replays. (#18)
- Errors are recorded and raised again as the same type. (#19)
- Secrets are redacted from responses as well as requests, under more variable names. (#20)
- Different test ids never share a tape, however similar they look. (#21)
- LangChain callbacks fire on replay, so token usage and LangGraph message streaming work. (#22)

## [0.1.7] - 2026-08-23

### Added

- `Recorder.local_tools`, and `patched_langchain(recorder, local_tools=...)`, name the tools whose
  effect is the point, such as writing a file. They run on replay instead of being answered from the
  tape, and still take their place in the recorded order. Empty by default.

## [0.1.6] - 2026-08-21

### Fixed

- **A state-mutating tool replays as a `Command`, not as a dict.** LangGraph's `Command` is what a
  tool returns when it updates graph state instead of producing a value. It is a dataclass, so it has
  no `model_dump`, so it fell through to the tape as a plain dict and came back as one —
  `TypeError: Tool write_todos returned unexpected type: <class 'dict'>`, which stopped a whole-build
  recording from replaying at all. Its `update` carries graph state and that routinely contains
  messages, so the round trip recurses: containers are walked and every message inside is tagged and
  rebuilt. This is the RESPONSE half of the same family as 0.1.5, which fixed the REQUEST half.

## [0.1.5] - 2026-08-21

### Fixed

- **A tool's identity is what was asked, not how it was delivered.** LangChain v1 hands
  framework-injected parameters in alongside the model's own arguments, and a tool that declares one
  — deepagents' file tools take a `ToolRuntime` — had that object's repr folded into its fingerprint.
  A `ToolRuntime` reprs the whole message state, message IDs included, and those are fresh UUIDs on
  every run, so `read_file('/skills/kmp/SKILL.md')` fingerprinted DIFFERENTLY FROM ITSELF between two
  identical runs. Measured on a whole-build tape: every tool call drifted and a 14-minute recording
  could not be replayed once. `runtime`, `config`, `callbacks`, `run_manager`, `state`, `store` and
  `tool_call_id` are now excluded from a tool request; the tool's NAME and the arguments the MODEL
  chose still address it.

## [0.1.0] - 2026-08-12

Initial release.

### Added

- **Record/replay core.** `Recorder` serves a test's model calls from tape, from the network, or
  refuses — the whole state machine, testable without patching anything.
- **Five modes** (`RECORD`, `RECORD_NEW`, `REPLAY`, `REPLAY_OR_RECORD`, `OFF`), each answering what
  happens on a cassette miss. `REPLAY` is the default and never reaches the network.
- **Order keying with fingerprint validation.** Call order addresses an interaction so prompt edits
  do not invalidate a tape; a request fingerprint validates it so a stale tape cannot pass silently.
  A mismatch invalidates the interaction *and its tail*, since in an agentic loop a re-answered call
  changes every prompt after it.
- **Filesystem storage by default** — `<name>.jsonl.zst`, one tape per test. zstd level 9 chosen by
  measurement over gzip and msgpack; lossless, appendable, readable with `zstdcat`.
- **Compaction on clean finish**, recovering the ~44% that per-call framing costs, without giving up
  durability while recording.
- **Pluggable backends** via the `CassetteStore` protocol (`FileStore`, `MemoryStore`).
- **Narrow interception** (`patched`, `patched_all`) — one method on one class, restored
  unconditionally, so the application under test contains no LLMTivo code.
- **pytest plugin** — an `llmtivo` fixture, `--llmtivo` / `--llmtivo-dir`, and a per-test marker.
- **Secret scrubbing on the way in**, because cassettes are committed and git history is permanent.
