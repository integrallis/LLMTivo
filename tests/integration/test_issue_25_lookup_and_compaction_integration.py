"""#25: real answers are found whatever order they are asked for in."""

from __future__ import annotations

from openai import OpenAI
from openai.resources.chat.completions import Completions

from llmtivo import Recorder, patched

from .conftest import replay_of, requires

WORDS = ["cat", "dog", "cow"]


def ask(recorder: Recorder, words: list[str]) -> dict[str, str | None]:
    with patched(Completions, "create", recorder):
        return {
            word: OpenAI()
            .chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": f"What noise does a {word} make? One word."}],
            )
            .choices[0]
            .message.content
            for word in words
        }


def test_real_answers_are_served_by_question_when_the_order_changed(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    live = ask(llmtivo.recorder, WORDS)
    replay = replay_of(llmtivo)
    assert ask(replay, WORDS[::-1]) == live
    assert replay.unplayed == 0
