"""#24: real embeddings, through each client, come back exactly from half the space."""

from __future__ import annotations

import json

import pytest
from langchain_openai import OpenAIEmbeddings
from openai import OpenAI
from openai.resources.embeddings import Embeddings

from llmtivo import Recorder, patched
from llmtivo.langchain import patched_langchain

from .conftest import requires, twice

MODEL = "text-embedding-3-small"


def native(recorder: Recorder) -> list[float]:
    with patched(Embeddings, "create", recorder):
        return OpenAI().embeddings.create(model=MODEL, input="a cat").data[0].embedding


def langchain(recorder: Recorder) -> list[float]:
    with patched_langchain(recorder):
        return OpenAIEmbeddings(model=MODEL).embed_query("a cat")


@pytest.mark.parametrize("app", [native, langchain])
def test_a_real_embedding_is_stored_as_float32(llmtivo, recording, app):
    if recording:
        requires("OPENAI_API_KEY")

    live, replayed = twice(llmtivo, app)
    assert len(live) == 1536
    assert replayed == live

    [item] = llmtivo.recorder.cassette.load()
    stored = json.dumps(item.response)
    assert '"f32"' in stored
    assert len(stored) < len(json.dumps(live)) / 2
