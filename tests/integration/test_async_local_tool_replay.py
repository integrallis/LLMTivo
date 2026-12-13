"""Verify that LangGraph runs an async local tool during replay."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.graph import START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from llmtivo import MemoryStore, Mode, Recorder
from llmtivo.langchain import patched_langchain

pytestmark = pytest.mark.integration


def test_async_local_tool_writes_on_langgraph_replay(tmp_path: Path) -> None:
    target = tmp_path / "recorded.txt"

    @tool
    async def write_file(text: str) -> str:
        """Write text to the test's output file."""
        target.write_text(text, encoding="utf-8")
        return "ok"

    graph = StateGraph(MessagesState)
    graph.add_node("tools", ToolNode([write_file]))
    graph.add_edge(START, "tools")
    app = graph.compile()
    call = {"name": "write_file", "args": {"text": "hello"}, "id": "1", "type": "tool_call"}
    store = MemoryStore()

    async def run(mode: Mode) -> None:
        recorder = Recorder(store, "async-local-tool", mode=mode)
        with patched_langchain(recorder, local_tools=["write_file"]):
            await app.ainvoke({"messages": [AIMessage("", tool_calls=[call])]})

    asyncio.run(run(Mode.RECORD))
    target = tmp_path / "replayed.txt"
    asyncio.run(run(Mode.REPLAY))

    assert target.read_text(encoding="utf-8") == "hello"
