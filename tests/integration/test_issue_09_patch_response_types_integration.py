"""Patching a native SDK method must replay the SDK's own response type."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
from openai import OpenAI
from openai.resources.chat.completions import Completions
from openai.types.chat import ChatCompletion, ChatCompletionChunk

from llmtivo.plugin import LLMTivo

from .conftest import requires, twice

if TYPE_CHECKING:
    from llmtivo import Recorder

pytestmark = pytest.mark.integration


def ask(**kwargs: Any) -> Any:
    return OpenAI().chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Reply with exactly: PONG"}],
        max_tokens=16,
        **kwargs,
    )


def test_an_openai_completion_replays_as_a_completion(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    def app(recorder: Recorder) -> Any:
        with LLMTivo(recorder).patch(Completions, "create"):
            return ask()

    live, replayed = twice(llmtivo, app)
    assert isinstance(live, ChatCompletion)
    assert "PONG" in live.choices[0].message.content
    assert replayed == live


def test_an_openai_stream_records_and_replays(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    def app(recorder: Recorder) -> list[Any]:
        with LLMTivo(recorder).patch(Completions, "create"), ask(stream=True) as stream:
            return list(stream)

    live, replayed = twice(llmtivo, app)
    assert len(live) > 1
    assert all(isinstance(chunk, ChatCompletionChunk) for chunk in live)
    assert replayed == live
