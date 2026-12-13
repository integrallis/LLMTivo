"""#32: token counts come from what real providers said."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from llmtivo.http import patched_http
from llmtivo.usage import tokens

from .conftest import requires
from .test_issue_26_http_seam_integration import (
    anthropic_messages,
    anthropic_stream,
    gemini,
    gemini_stream,
    ollama_native_stream,
    openai_chat,
    openai_responses,
)

if TYPE_CHECKING:
    from llmtivo import Recorder

APPS = [
    anthropic_messages,
    anthropic_stream,
    gemini,
    gemini_stream,
    ollama_native_stream,
    openai_chat,
    openai_responses,
]


@pytest.mark.local_server
def test_every_providers_usage_is_counted(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY")
    recorder: Recorder = llmtivo.recorder
    for app in APPS:
        with patched_http(recorder):
            app()
    used = [tokens(item.response) for item in recorder.cassette.load()]
    assert len(used) == len(APPS)
    for app, (into, out) in zip(APPS, used, strict=True):
        assert 5 < into < 100, app.__name__
        assert 0 < out < 100, app.__name__


@pytest.mark.parametrize("app", [openai_chat])
def test_usage_matches_what_the_sdk_says(llmtivo, recording, app):
    if recording:
        requires("OPENAI_API_KEY")
    with llmtivo.http():
        usage = app().usage
    [item] = llmtivo.recorder.cassette.load()
    assert tokens(item.response) == (usage.prompt_tokens, usage.completion_tokens)
