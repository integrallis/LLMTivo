"""#30: a real prompt that changes on every run replays."""

from __future__ import annotations

import datetime
import uuid

import pytest
from openai import OpenAI
from openai.resources.chat.completions import Completions

from llmtivo import FingerprintDrift, Recorder, patched
from llmtivo.normalizers import ISO_DATES, UUIDS

from .conftest import replay_of, requires


@pytest.fixture(scope="session")
def llmtivo_normalizers():
    return [ISO_DATES, UUIDS]


def ask(recorder: Recorder, question: str = "Reply with the single word PONG.") -> str | None:
    now, request = datetime.datetime.now(datetime.UTC).isoformat(), uuid.uuid4()
    with patched(Completions, "create", recorder):
        answer = OpenAI().chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": f"It is {now}. This is request {request}."},
                {"role": "user", "content": question},
            ],
        )
    return answer.choices[0].message.content


def test_a_prompt_with_the_time_and_an_id_replays(llmtivo, recording):
    """Committed, so every later run of this suite is another day asking the same question."""
    if recording:
        requires("OPENAI_API_KEY")

    assert "PONG" in (ask(llmtivo.recorder) or "")
    with pytest.raises(FingerprintDrift) as drift:
        ask(replay_of(llmtivo), "Reply with the single word PING.")  # has no normalizers
    assert "PONG" in str(drift.value)
    assert "PING" in str(drift.value)
