"""The fixture's `patch` must replay the type the live call returned."""

from __future__ import annotations

from langchain_core.messages import ToolMessage
from langchain_core.tools import StructuredTool, tool
from notes import Notes

from llmtivo import MemoryStore, Mode, Recorder
from llmtivo.plugin import LLMTivo


def test_patch_replays_a_message(tmp_path):
    notes = Notes(tmp_path, a="hello")

    @tool
    def read(name: str) -> str:
        """Read a note."""
        return notes.read(name)

    call = {"name": "read", "args": {"name": "a"}, "id": "1", "type": "tool_call"}
    store = MemoryStore()
    for mode in (Mode.RECORD, Mode.REPLAY):
        with LLMTivo(Recorder(store, "t", mode=mode)).patch(StructuredTool, "invoke"):
            answer = read.invoke(call)
        assert isinstance(answer, ToolMessage), f"{mode} returned {type(answer).__name__}"
        assert answer.content == "hello"
