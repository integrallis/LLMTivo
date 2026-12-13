"""A real model that echoes a credential must not put it on a committed tape."""

from __future__ import annotations

import json

import pytest

from llmtivo.langchain import patched_langchain

from .conftest import requires
from .test_langchain_live import openai_model

pytestmark = pytest.mark.integration

SECRET = "violet-harbor-4471-kestrel"  # made up, and treated as one because of the variable below


@pytest.fixture(autouse=True)
def _planted(monkeypatch):
    monkeypatch.setenv("LLMTIVO_DEMO_API_KEY", SECRET)


@pytest.mark.parametrize("streamed", [False, True], ids=["invoke", "stream"])
def test_a_secret_in_a_real_chat_response_is_redacted(_planted, llmtivo, recording, streamed):
    if recording:
        requires("OPENAI_API_KEY")

    prompt = f"Repeat this phrase exactly, and nothing else: {SECRET}"
    with patched_langchain(llmtivo.recorder):
        if streamed:
            answer = "".join(str(c.content) for c in openai_model().stream(prompt))
        else:
            answer = str(openai_model().invoke(prompt).content)

    tape = llmtivo.recorder.cassette.load()
    stored = json.dumps([[i.request, i.response, i.meta] for i in tape])
    assert len(tape) == 1
    assert SECRET not in stored
    if streamed:  # no single chunk holds all of it, but together they would
        assert SECRET not in "".join(str(chunk["content"]) for chunk in tape[0].response)
    assert (SECRET in answer) if recording else ("REDACTED" in answer)
