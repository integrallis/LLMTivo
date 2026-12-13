"""A `prompt | model` node fed from LangGraph state must replay its own recording."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from llmtivo.langchain import patched_langchain

from .conftest import requires, twice
from .test_langchain_live import openai_model

if TYPE_CHECKING:
    from llmtivo import Recorder

pytestmark = pytest.mark.integration


def test_a_prompt_chain_in_a_graph_replays(llmtivo, recording):
    from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
    from langgraph.graph import START, MessagesState, StateGraph

    if recording:
        requires("OPENAI_API_KEY")

    def node(state: MessagesState) -> dict[str, Any]:
        prompt = ChatPromptTemplate([("system", "Be brief."), MessagesPlaceholder("messages")])
        return {"messages": [(prompt | openai_model()).invoke({"messages": state["messages"]})]}

    graph = StateGraph(MessagesState)
    graph.add_node("n", node)
    graph.add_edge(START, "n")
    app = graph.compile()

    def run(recorder: Recorder) -> str:
        # add_messages gives the human message a fresh UUID on every run
        with patched_langchain(recorder):
            return app.invoke({"messages": [("user", "Reply with exactly: PONG")]})["messages"][
                -1
            ].content

    live, replayed = twice(llmtivo, run)
    assert "PONG" in live
    assert replayed == live
