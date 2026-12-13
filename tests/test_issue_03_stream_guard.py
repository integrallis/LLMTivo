"""The re-entrancy guard must cover a stream while it advances, and only then."""

from __future__ import annotations

import asyncio

from langchain_core.tools import BaseTool, StructuredTool, tool
from notes import Notes

from llmtivo import Cassette, MemoryStore, Mode, Recorder, patched_all


def test_a_stream_that_delegates_to_invoke_is_recorded_once(tmp_path):
    notes = Notes(tmp_path, a="hello")

    @tool
    def read(name: str) -> str:
        """Read a note."""
        return notes.read(name)

    store = MemoryStore()
    # LangChain's own `Runnable.stream` is `yield self.invoke(...)` unless a class does better
    targets = [(BaseTool, "invoke"), (StructuredTool, "stream")]
    with patched_all(targets, Recorder(store, "t", mode=Mode.RECORD)):
        assert list(read.stream({"name": "a"})) == ["hello"]
    assert len(Cassette(store, "t")) == 1


def test_a_call_made_between_async_chunks_is_recorded(tmp_path):
    notes = Notes(tmp_path, outer="one\ntwo", inner="between chunks")

    async def consume() -> None:
        async for line in notes.alines("outer"):
            if line == "one":
                assert await notes.aread("inner") == "between chunks"

    store = MemoryStore()
    targets = [(Notes, "aread"), (Notes, "alines")]
    with patched_all(targets, Recorder(store, "t", mode=Mode.RECORD)):
        asyncio.run(consume())
    assert len(Cassette(store, "t")) == 2
