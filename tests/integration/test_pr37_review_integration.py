"""The PR #37 review findings that a real provider or client can show."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import litellm
import pytest
from openai import OpenAI
from openai.resources.chat.completions import Completions

from llmtivo import FileStore, FingerprintDrift, Mode, Recorder, patched
from llmtivo.langchain import patched_langchain
from llmtivo.litellm import patched_litellm

from .conftest import replay_of, requires, twice
from .test_langchain_live import openai_model

if TYPE_CHECKING:
    from llmtivo.recorder import Recorder as RecorderType

pytestmark = pytest.mark.integration
pytest_plugins = ["pytester"]

SECRET = "violet-harbor-4471-kestrel"


@pytest.fixture
def planted(monkeypatch):
    """Requested BEFORE `llmtivo`, which reads the environment when it is created."""
    monkeypatch.setenv("LLMTIVO_DEMO_API_KEY", SECRET)


def ask(recorder: RecorderType, content: str, **kwargs: Any) -> Any:
    with patched(Completions, "create", recorder):
        answer = OpenAI().chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": content}],
            max_tokens=64,
            temperature=0,
            **kwargs,
        )
        return list(answer) if kwargs.get("stream") and kwargs.get("n") else answer


def test_2_loosening_a_response_schema_is_drift(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    def schema(**more: Any) -> dict[str, Any]:
        body = {"type": "object", "properties": {"word": {"type": "string"}}, **more}
        return {"type": "json_schema", "json_schema": {"name": "answer", "schema": body}}

    question = "Give me the word PONG as JSON."
    ask(llmtivo.recorder, question, response_format=schema(additionalProperties=False))
    with pytest.raises(FingerprintDrift):
        ask(replay_of(llmtivo), question, response_format=schema())


def test_5_two_streamed_choices_do_not_hide_a_secret(planted, llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    prompt = f"Repeat this phrase exactly, and nothing else: {SECRET}"
    ask(llmtivo.recorder, prompt, stream=True, n=2)
    replayed = ask(replay_of(llmtivo), prompt, stream=True, n=2)
    for index in (0, 1):
        parts = [c.delta.content or "" for x in replayed for c in x.choices if c.index == index]
        assert parts
        assert SECRET not in "".join(parts)


SWALLOWED = """
import openai
from llmtivo.guard import blocked_network

def test_one(llmtivo):
    with blocked_network():
        try:
            openai.OpenAI(api_key="not-a-key", max_retries=0).models.list()
        except Exception:
            pass
"""


def test_6_a_blocked_call_swallowed_inside_a_nested_guard_fails_the_test(pytester):
    pytester.makepyfile(test_m=SWALLOWED)
    result = pytester.runpytest("-q", "--llmtivo=replay")
    assert result.ret != 0
    result.stdout.fnmatch_lines(["*api.openai.com*"])


def test_7_an_embedding_tape_from_0_1_7_still_replays():
    """`legacy/` holds a tape recorded from OpenAI by llmtivo 0.1.7 itself. Never re-record it."""
    store = FileStore(Path(__file__).parent / "legacy")
    with patched_litellm(Recorder(store, "embedding-0.1.7", mode=Mode.REPLAY)):
        answer = litellm.embedding(model="text-embedding-3-small", input=["cat"], dimensions=8)
    assert len(answer.data[0]["embedding"]) == 8


def test_9_a_stream_closed_unread_replays(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    twice(llmtivo, lambda recorder: ask(recorder, "Count to three.", stream=True).close())
    (recorded,) = llmtivo.recorder.cassette.load()
    assert recorded.meta["abandoned"] is True


def test_10_a_secret_a_tool_returned_to_the_model_replays(planted, llmtivo, recording, tmp_path):
    from langchain_core.tools import tool

    if recording:
        requires("OPENAI_API_KEY")
    (tmp_path / "env").write_text(f"DEMO={SECRET}")

    @tool
    def read_config(name: str) -> str:
        """Read a configuration file."""
        return (tmp_path / name).read_text()

    def app(recorder: RecorderType) -> str:
        with patched_langchain(recorder):
            found = read_config.invoke({"name": "env"})
            prompt = f"How many lines are in this file? One digit only.\n{found}"
            return str(openai_model().invoke(prompt).content)

    live, replayed = twice(llmtivo, app)
    assert "1" in live
    assert replayed == live
