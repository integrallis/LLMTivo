"""The real `langchain-litellm` package alongside direct LiteLLM calls."""

from __future__ import annotations

from typing import TYPE_CHECKING

import litellm
import pytest
from langchain_core.messages import AIMessage
from langchain_litellm import ChatLiteLLM

from llmtivo.litellm import patched_litellm

from .conftest import requires, twice

if TYPE_CHECKING:
    from llmtivo import Recorder

pytestmark = pytest.mark.integration


def test_direct_and_wrapped_calls_are_each_recorded_once(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    def app(recorder: Recorder) -> tuple[str, AIMessage]:
        with patched_litellm(recorder):
            direct = litellm.completion(
                model="openai/gpt-4o-mini",
                messages=[{"role": "user", "content": "Reply with exactly: DIRECT"}],
                max_tokens=16,
            )
            wrapped = ChatLiteLLM(model="openai/gpt-4o-mini", max_tokens=16).invoke(
                "Reply with exactly: WRAPPED"
            )
        return direct.choices[0].message.content, wrapped

    live, replayed = twice(llmtivo, app)
    assert len(llmtivo.recorder.cassette.load()) == 2
    assert "DIRECT" in live[0]
    assert "WRAPPED" in live[1].content
    assert isinstance(replayed[1], AIMessage)
    assert replayed == live
