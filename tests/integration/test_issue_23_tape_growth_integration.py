"""#23: a real conversation is stored once, not once per turn."""

from __future__ import annotations

import json

from openai import OpenAI
from openai.resources.chat.completions import Completions

from llmtivo import Recorder, patched

from .conftest import requires, twice

TOPIC = "Answer in one word, and nothing else. " * 5


def converse(recorder: Recorder) -> list[str | None]:
    client, history, answers = OpenAI(), [], []
    with patched(Completions, "create", recorder):
        for question in ("a fruit", "a colour", "a metal", "a river"):
            history.append({"role": "user", "content": f"{TOPIC}Name {question}."})
            reply = client.chat.completions.create(model="gpt-4o-mini", messages=list(history))
            # the SDK's own object goes back into the history, as applications do
            history.append(reply.choices[0].message)
            answers.append(reply.choices[0].message.content)
    return answers


def test_each_message_of_a_conversation_is_on_the_tape_once(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    live, replayed = twice(llmtivo, converse)
    assert replayed == live

    cassette = llmtivo.recorder.cassette
    assert len(cassette.load()[-1].request["messages"]) == 7, "and the whole of it can be read back"
    lines = list(cassette.store.read_lines(cassette._active))
    for question in ("a fruit", "a colour", "a metal", "a river"):
        assert "".join(lines).count(f"Name {question}.") == 1
    assert json.loads(lines[-1])["schema"] == 3
