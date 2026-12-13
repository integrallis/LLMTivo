"""A tool's RESULT is not its EFFECT — a local tool must still run on replay.

MEASURED in KMPilot 2026-08-23, and it made a whole-build tape useless:

  * the tape carried 107 tool executions (write_file 13, edit_file 4, execute 10, …);
  * on replay `Recorder.call` returns the recorded result WITHOUT calling `perform()`, so
    `write_file` answered "Updated file …" and NO FILE WAS WRITTEN;
  * the codegen pass asks the DISK (`_surface_digest`), saw nothing, and appended a nudge —
    "You wrote no file. Everything you just typed was discarded" — which does not exist in the
    recording, so every later prompt drifted and the tape could never replay;
  * worse than drift: the replayed build handed gradle an EMPTY sandbox, so the test could not
    have proved what it claims even if the fingerprints had matched.

The module's own comment gives the real reason to tape a tool: "a tool that hits an API is billed
and non-deterministic on every replay". `write_file` is neither. The distinction is NETWORK tools
(tape the result — that is the point) versus LOCAL tools (RUN them — the effect is the point).

Both still take an ordinal, so one sequence keeps model and tool in real order either way.
"""

from __future__ import annotations

import asyncio

from llmtivo.recorder import Mode, Recorder
from llmtivo.store import MemoryStore

STORE = MemoryStore()


def _rec(_tmp, mode):
    """One store across both arms — record then replay off the same tape."""
    return Recorder(STORE, "t::local-tool", mode=mode)


def test_a_local_tool_PERFORMS_on_replay_instead_of_being_served(tmp_path):
    STORE.__init__()
    ran = []

    def perform():
        ran.append(1)
        return "did the work"

    rec = _rec(tmp_path, Mode.RECORD)
    rec.call({"tool": "write_file", "args": {"p": "x"}}, perform)
    assert ran == [1]

    replay = _rec(tmp_path, Mode.REPLAY)
    replay.local_tools = {"write_file"}  # the policy under test
    out = replay.call({"tool": "write_file", "args": {"p": "x"}}, perform)
    assert ran == [1, 1], "the local tool was served from tape; its side effect never happened"
    assert out == "did the work"


def test_async_replay_awaits_only_the_local_tool():
    store = MemoryStore()
    ran: list[str] = []
    local = {"tool": "write_file", "args": {"p": "x"}}
    remote = {"tool": "web_search", "args": {"q": "x"}}

    async def perform_local() -> str:
        ran.append("local")
        return "written"

    async def perform_remote() -> str:
        ran.append("remote")
        return "recorded result"

    async def record_and_replay() -> None:
        recorder = Recorder(store, "async-tool", mode=Mode.RECORD)
        await recorder.acall(local, perform_local)
        await recorder.acall(remote, perform_remote)

        replay = Recorder(store, "async-tool", mode=Mode.REPLAY)
        replay.local_tools = {"write_file"}
        assert await replay.acall(local, perform_local) == "written"
        assert await replay.acall(remote, perform_remote) == "recorded result"

    asyncio.run(record_and_replay())
    assert ran == ["local", "remote", "local"]


def test_a_NETWORK_tool_is_still_served_from_tape(tmp_path):
    """The reason tools are taped at all: billed and non-deterministic."""
    STORE.__init__()
    ran = []
    rec = _rec(tmp_path, Mode.RECORD)
    rec.call({"tool": "web_search", "args": {"q": "x"}}, lambda: (ran.append(1), "results")[1])

    replay = _rec(tmp_path, Mode.REPLAY)
    replay.local_tools = {"write_file"}
    out = replay.call(
        {"tool": "web_search", "args": {"q": "x"}}, lambda: (ran.append(1), "live")[1]
    )
    assert ran == [1], (
        "a network tool was re-executed on replay — that is billed and non-deterministic"
    )
    assert out == "results"


def test_a_model_call_is_never_performed_on_replay(tmp_path):
    """The policy must not leak into model calls, which is the whole point of a tape."""
    STORE.__init__()
    ran = []
    rec = _rec(tmp_path, Mode.RECORD)
    rec.call({"model": "m", "messages": []}, lambda: (ran.append(1), "answer")[1])

    replay = _rec(tmp_path, Mode.REPLAY)
    replay.local_tools = {"write_file"}
    assert (
        replay.call({"model": "m", "messages": []}, lambda: (ran.append(1), "live")[1]) == "answer"
    )
    assert ran == [1]
