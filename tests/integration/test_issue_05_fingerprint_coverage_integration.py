"""What was asked through the real SDKs must be what is fingerprinted."""

from __future__ import annotations

import pytest
from anthropic import Anthropic
from anthropic.resources.messages import Messages
from openai import OpenAI
from openai.resources.chat.completions import Completions
from pydantic import BaseModel

from llmtivo import FingerprintDrift, Recorder, patched

from .conftest import replay_of, requires, twice

pytestmark = pytest.mark.integration


def ask(recorder: Recorder, system: str) -> None:
    with patched(Messages, "create", recorder):
        Anthropic().messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=16,
            system=system,
            messages=[{"role": "user", "content": "Say hi."}],
        )


def test_a_changed_system_prompt_is_drift(llmtivo, recording):
    if recording:
        requires("ANTHROPIC_API_KEY")

    ask(llmtivo.recorder, "You are terse.")
    ask(replay_of(llmtivo), "You are terse.")
    with pytest.raises(FingerprintDrift):
        ask(replay_of(llmtivo), "You are a pirate.")


class Answer(BaseModel):
    word: str


class LongerAnswer(BaseModel):
    word: str
    why: str


def parse(recorder: Recorder, schema: type[BaseModel]) -> BaseModel | None:
    with patched(Completions, "parse", recorder):
        answer = OpenAI().chat.completions.parse(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": "Give me the word PONG."}],
            response_format=schema,
        )
    return answer.choices[0].message.parsed


def test_a_structured_answer_replays_and_a_changed_schema_is_drift(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    live, replayed = twice(llmtivo, lambda recorder: parse(recorder, Answer))
    assert isinstance(live, Answer)
    assert replayed == live
    with pytest.raises(FingerprintDrift):
        parse(replay_of(llmtivo), LongerAnswer)
