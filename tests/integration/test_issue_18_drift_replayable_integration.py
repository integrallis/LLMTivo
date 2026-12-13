"""A run healed by `replay-or-record` must leave a tape of that run, with a real model."""

from __future__ import annotations

import pytest

from llmtivo import Cassette, MemoryStore, Mode, Recorder
from llmtivo.langchain import patched_langchain

from .conftest import replay_of, requires
from .test_langchain_live import openai_model

pytestmark = pytest.mark.integration


def ask(recorder: Recorder, words: list[str]) -> list[str]:
    with patched_langchain(recorder):
        return [str(openai_model().invoke(f"Reply with only: {w}").content) for w in words]


def test_a_drifted_chat_run_can_be_replayed(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")
        store = MemoryStore()
        ask(Recorder(store, "t", mode=Mode.RECORD), ["apple", "brick", "cloud"])
        ask(Recorder(store, "t", mode=Mode.REPLAY_OR_RECORD), ["brick", "xenon", "cloud"])
        # the HEALED tape is the one committed, so every later run replays it too
        for interaction in Cassette(store, "t").load():
            llmtivo.recorder.cassette.append(interaction)

    answers = ask(replay_of(llmtivo), ["brick", "xenon", "cloud"])
    assert [a.lower().strip(". ") for a in answers] == ["brick", "xenon", "cloud"]
