"""A local tool runs on replay, but a recorded call INSIDE it must still come from the tape."""

from __future__ import annotations

from langchain_core.tools import tool
from notes import Notes

from llmtivo import MemoryStore, Mode, Recorder
from llmtivo.langchain import patched_langchain


def test_a_recorded_call_inside_a_local_tool_is_served_from_tape(tmp_path):
    notes = Notes(tmp_path, price="10")

    @tool
    def look_up(name: str) -> str:
        """Recorded: what it reads can change between runs."""
        return notes.read(name)

    @tool
    def report(name: str) -> str:
        """Local: writes a file, so it has to run on replay too."""
        text = f"{name} is {look_up.invoke({'name': name})}"
        (tmp_path / "report").write_text(text)
        return text

    store = MemoryStore()
    with patched_langchain(Recorder(store, "t", mode=Mode.RECORD), local_tools=["report"]):
        assert report.invoke({"name": "price"}) == "price is 10"

    (tmp_path / "price").write_text("99")
    (tmp_path / "report").unlink()
    with patched_langchain(Recorder(store, "t", mode=Mode.REPLAY), local_tools=["report"]):
        assert report.invoke({"name": "price"}) == "price is 10", "the inner call went live"
    assert (tmp_path / "report").read_text() == "price is 10"
