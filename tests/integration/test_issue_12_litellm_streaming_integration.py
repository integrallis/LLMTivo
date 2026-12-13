"""Real LiteLLM streaming, sync and async."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import litellm
import pytest

from llmtivo.litellm import patched_litellm

from .conftest import requires, twice

if TYPE_CHECKING:
    from llmtivo import Recorder

pytestmark = pytest.mark.integration

CALL: dict[str, Any] = {
    "model": "openai/gpt-4o-mini",
    "messages": [{"role": "user", "content": "Count: one two three"}],
    "max_tokens": 32,
    "temperature": 0,
    "stream": True,
}


def _texts(chunks: list[Any]) -> list[str]:
    return [c.choices[0].delta.content or "" for c in chunks]


def test_a_sync_stream_records_and_replays(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    def app(recorder: Recorder) -> list[str]:
        with patched_litellm(recorder):
            return _texts(list(litellm.completion(**CALL)))

    live, replayed = twice(llmtivo, app)
    assert len(live) > 1
    assert "two" in "".join(live).lower()
    assert replayed == live


def test_an_async_stream_records_and_replays(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    async def go() -> list[str]:
        return _texts([c async for c in await litellm.acompletion(**CALL)])

    def app(recorder: Recorder) -> list[str]:
        with patched_litellm(recorder):
            return asyncio.run(go())

    live, replayed = twice(llmtivo, app)
    assert len(live) > 1
    assert "two" in "".join(live).lower()
    assert replayed == live
