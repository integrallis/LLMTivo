"""Concurrent awaited calls through real LangChain and LangGraph."""

from __future__ import annotations

import asyncio
import operator
from typing import TYPE_CHECKING, Annotated, Any, TypedDict

import pytest

from llmtivo.langchain import patched_langchain

from .conftest import requires, twice
from .test_langchain_live import openai_model

if TYPE_CHECKING:
    from llmtivo import Recorder

pytestmark = pytest.mark.integration

WORDS = ["apple", "brick", "cloud"]


class State(TypedDict):
    answers: Annotated[list[str], operator.add]


def test_abatch_records_every_call(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    def app(recorder: Recorder) -> list[str]:
        with patched_langchain(recorder):
            answers = asyncio.run(openai_model().abatch([f"Reply with only: {w}" for w in WORDS]))
        return [str(a.content) for a in answers]

    live, replayed = twice(llmtivo, app)
    assert len(llmtivo.recorder.cassette.load()) == 3
    assert [w in a.lower() for w, a in zip(WORDS, live, strict=True)] == [True] * 3
    assert replayed == live


def test_parallel_graph_nodes_are_all_recorded(llmtivo, recording):
    from langgraph.graph import START, StateGraph

    if recording:
        requires("OPENAI_API_KEY")

    graph = StateGraph(State)
    for word in WORDS:

        async def node(_state: State, word: str = word) -> dict[str, Any]:
            answer = await openai_model().ainvoke(f"Reply with only: {word}")
            return {"answers": [str(answer.content)]}

        graph.add_node(word, node)
        graph.add_edge(START, word)

    def app(recorder: Recorder) -> list[str]:
        with patched_langchain(recorder):
            return sorted(asyncio.run(graph.compile().ainvoke({"answers": []}))["answers"])

    live, replayed = twice(llmtivo, app)
    assert len(llmtivo.recorder.cassette.load()) == 3
    assert len(live) == 3
    assert replayed == live
