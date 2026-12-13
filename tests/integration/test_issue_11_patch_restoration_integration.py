"""Patching one chat model class must not hide it from a later `patched_langchain`."""

from __future__ import annotations

import pytest
from langchain_openai import ChatOpenAI

from llmtivo import patched
from llmtivo.langchain import langchain_request, patched_langchain

from .conftest import requires

pytestmark = pytest.mark.integration


def test_the_langchain_seam_still_works_after_a_direct_patch(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    class Model(ChatOpenAI):
        """Local, so a leaked patch cannot reach another test."""

    model = Model(model="gpt-4o-mini", temperature=0, max_tokens=16)
    with patched(Model, "invoke", llmtivo.recorder, build_request=langchain_request):
        model.invoke("Reply with exactly: ONE")
    with patched_langchain(llmtivo.recorder):
        model.invoke("Reply with exactly: TWO")
    assert len(llmtivo.recorder.cassette.load()) == 2
