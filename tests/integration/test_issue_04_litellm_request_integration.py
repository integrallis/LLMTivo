"""Strict replay of a real `litellm.embedding` must refuse a different input."""

from __future__ import annotations

import litellm
import pytest

from llmtivo import FingerprintDrift, Recorder
from llmtivo.litellm import patched_litellm

from .conftest import replay_of, requires, twice

pytestmark = pytest.mark.integration


def embed(recorder: Recorder, text: str) -> list[float]:
    with patched_litellm(recorder):
        answer = litellm.embedding(model="text-embedding-3-small", input=[text], dimensions=8)
    return list(answer.data[0]["embedding"])


def test_replay_refuses_a_different_embedding_input(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    live, replayed = twice(llmtivo, lambda recorder: embed(recorder, "cat"))
    assert len(live) == 8
    assert replayed == live
    with pytest.raises(FingerprintDrift):
        embed(replay_of(llmtivo), "a completely different text")
