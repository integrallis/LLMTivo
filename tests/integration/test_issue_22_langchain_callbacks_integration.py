"""LangGraph's `stream_mode="messages"` must stream the same tokens on replay."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from llmtivo.langchain import patched_langchain

from .conftest import requires, twice
from .test_langchain_live import openai_model

if TYPE_CHECKING:
    from llmtivo import Recorder

pytestmark = pytest.mark.integration


def test_message_streaming_is_the_same_on_replay(llmtivo, recording):
    from langgraph.graph import START, MessagesState, StateGraph

    if recording:
        requires("OPENAI_API_KEY")

    graph = StateGraph(MessagesState)
    graph.add_node("n", lambda state: {"messages": [openai_model().invoke(state["messages"])]})
    graph.add_edge(START, "n")
    compiled = graph.compile()

    def app(recorder: Recorder) -> list[Any]:
        question = {"messages": [("user", "Count: one two three four five")]}
        with patched_langchain(recorder):
            return [m.content for m, _ in compiled.stream(question, stream_mode="messages")]

    live, replayed = twice(llmtivo, app)
    assert len(live) > 1
    assert "three" in "".join(live).lower()
    assert replayed == live
