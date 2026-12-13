"""An application that recovers from a real provider error must replay."""

from __future__ import annotations

from typing import TYPE_CHECKING

import openai
import pytest
from langchain_openai import ChatOpenAI

from llmtivo.langchain import patched_langchain

from .conftest import requires, twice
from .test_langchain_live import openai_model

if TYPE_CHECKING:
    from llmtivo import Recorder

pytestmark = pytest.mark.integration


def test_a_handled_provider_error_replays(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    def app(recorder: Recorder) -> tuple[int, str | None, str]:
        with patched_langchain(recorder):
            try:
                ChatOpenAI(model="gpt-no-such-model", max_retries=0).invoke("hi")
            except openai.NotFoundError as error:  # OpenAI's own 404
                answer = openai_model().invoke("Reply with exactly: PLAN B")
                return error.status_code, error.code, str(answer.content)
        raise AssertionError("that model should not exist")

    live, replayed = twice(llmtivo, app)
    assert live[:2] == (404, "model_not_found")
    assert "PLAN B" in live[2]
    assert replayed == live
