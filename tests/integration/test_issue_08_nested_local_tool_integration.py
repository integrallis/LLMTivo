"""A local sub-agent tool built on a real model must not reach the provider in REPLAY."""

from __future__ import annotations

from typing import TYPE_CHECKING

import httpx
import pytest
from langchain_openai import ChatOpenAI

from llmtivo.langchain import patched_langchain

from .conftest import requires, twice

if TYPE_CHECKING:
    from llmtivo import Recorder

pytestmark = pytest.mark.integration


def test_a_local_subagent_makes_no_live_call_on_replay(llmtivo, recording):
    from langchain_core.tools import tool

    if recording:
        requires("OPENAI_API_KEY")

    @tool
    def task(prompt: str) -> str:
        """A sub-agent."""
        # a fresh connection each time: the guard cannot stop one that is already open
        with httpx.Client() as http:
            model = ChatOpenAI(model="gpt-4o-mini", max_retries=0, http_client=http)
            return str(model.invoke(prompt).content)

    def app(recorder: Recorder) -> str:
        with patched_langchain(recorder, local_tools=["task"]):
            return str(task.invoke({"prompt": "Reply with exactly: PONG"}))

    live, replayed = twice(llmtivo, app)
    assert "PONG" in live
    assert replayed == live
