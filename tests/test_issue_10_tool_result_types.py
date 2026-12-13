"""A tool's result must come back equal, and of the same type."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from langchain_core.documents import Document
from langchain_core.tools import tool
from pydantic import BaseModel

from llmtivo import MemoryStore, Mode, Recorder
from llmtivo.langchain import patched_langchain


class Model(BaseModel):
    x: int


@dataclass
class Data:
    x: int


@pytest.mark.parametrize(
    "value",
    [[Document("a")], Model(x=1), Data(1), (1, 2), b"ab", {1: "a"}],
    ids=["documents", "pydantic", "dataclass", "tuple", "bytes", "int-keys"],
)
def test_a_tool_result_survives_replay(value):
    @tool
    def fetch(q: str):
        """Fetch."""
        return value

    store = MemoryStore()
    with patched_langchain(Recorder(store, "t", mode=Mode.RECORD)):
        fetch.invoke({"q": "x"})
    with patched_langchain(Recorder(store, "t", mode=Mode.REPLAY)):
        replayed = fetch.invoke({"q": "x"})
    assert type(replayed) is type(value)
    assert replayed == value


def test_an_unserialisable_artifact_names_the_tool():
    @tool(response_format="content_and_artifact")
    def opaque(q: str):
        """Return something JSON cannot hold."""
        return "content", object()

    call = {"name": "opaque", "args": {"q": "x"}, "id": "1", "type": "tool_call"}
    with (
        patched_langchain(Recorder(MemoryStore(), "t", mode=Mode.RECORD)),
        pytest.raises(Exception, match="opaque"),
    ):
        opaque.invoke(call)
