"""What counts as one call when a real model streams."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import httpx
import pytest
from langchain_openai import ChatOpenAI

from llmtivo.langchain import patched_langchain

from .conftest import requires, twice
from .test_langchain_live import anthropic_model

if TYPE_CHECKING:
    from llmtivo import Recorder

pytestmark = pytest.mark.integration


def test_a_stream_that_falls_back_to_invoke_is_recorded_once(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    def app(recorder: Recorder) -> str:
        model = ChatOpenAI(model="gpt-4o-mini", temperature=0, disable_streaming=True)
        with patched_langchain(recorder):
            return "".join(str(c.content) for c in model.stream("Reply with exactly: PONG"))

    live, replayed = twice(llmtivo, app)
    assert len(llmtivo.recorder.cassette.load()) == 1
    assert "PONG" in live
    assert replayed == live


def test_a_second_model_called_between_chunks_is_recorded(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY", "ANTHROPIC_API_KEY")

    def app(recorder: Recorder) -> tuple[str, str]:
        async def consume() -> tuple[str, str]:
            outer, inner = "", ""
            # its own connection pool: langchain-openai shares one between event loops otherwise
            model = ChatOpenAI(
                model="gpt-4o-mini",
                temperature=0,
                max_tokens=64,
                http_async_client=httpx.AsyncClient(),
            )
            async for chunk in model.astream("Count: one two three four five"):
                outer += str(chunk.content)
                if not inner:
                    inner = str((await anthropic_model().ainvoke("Reply with: BETWEEN")).content)
            return outer, inner

        with patched_langchain(recorder):
            return asyncio.run(consume())

    live, replayed = twice(llmtivo, app)
    assert {i.model for i in llmtivo.recorder.cassette.load()} == {
        "gpt-4o-mini",
        "claude-haiku-4-5-20251001",
    }
    assert "BETWEEN" in live[1]
    assert replayed == live
