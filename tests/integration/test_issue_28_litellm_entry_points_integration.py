"""#28: LiteLLM's other entry points, against real servers, and the most common way to import it."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import litellm
import pytest
from litellm import arerank, aresponses, atext_completion, completion, rerank, responses
from litellm import text_completion as complete_text

from llmtivo.litellm import patched_litellm

from .conftest import OLLAMA, OLLAMA_MODEL, RERANKER, requires, twice

if TYPE_CHECKING:
    from llmtivo import Recorder

ASK: dict[str, Any] = {"model": "openai/gpt-4o-mini", "input": "Reply with the single word PONG."}
COMPLETE: dict[str, Any] = {
    "model": f"text-completion-openai/{OLLAMA_MODEL}",
    "prompt": "def add(a, b):\n    return",
    "api_base": f"{OLLAMA}/v1",
    "api_key": "unused",
    "max_tokens": 8,
}
RANK: dict[str, Any] = {
    "model": "huggingface/cross-encoder/ms-marco-MiniLM-L6-v2",
    "query": "What do cats eat?",
    "documents": ["The stock market fell.", "Cats eat meat and fish."],
    "api_base": RERANKER,
    "api_key": "unused",
}


async def astreamed() -> list[Any]:
    return [event async for event in await aresponses(**ASK, stream=True)]


CALLS = {
    "responses": lambda: responses(**ASK),
    "aresponses": lambda: asyncio.run(aresponses(**ASK)),
    "responses-stream": lambda: list(responses(**ASK, stream=True)),
    "aresponses-stream": lambda: asyncio.run(astreamed()),
    "text_completion": lambda: complete_text(**COMPLETE),
    "atext_completion": lambda: asyncio.run(atext_completion(**COMPLETE)),
    "text_completion-stream": lambda: list(complete_text(**COMPLETE, stream=True)),
    "rerank": lambda: rerank(**RANK),
    "arerank": lambda: asyncio.run(arerank(**RANK)),
}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(name, marks=() if "responses" in name else pytest.mark.local_server)
        for name in CALLS
    ],
)
def test_an_entry_point_imported_by_name_replays_as_it_was(llmtivo, recording, name):
    if recording and "responses" in name:
        requires("OPENAI_API_KEY")

    def app(recorder: Recorder) -> Any:
        with patched_litellm(recorder):
            return CALLS[name]()

    live, replayed = twice(llmtivo, app)
    assert llmtivo.stats.total == 1, "an async entry point calls the sync one, and that is one call"
    if not isinstance(live, list):
        live, replayed = [live], [replayed]
    else:
        assert len(live) > 1
    # `==` would also compare the transport details LiteLLM keeps in private attributes
    assert [type(e) for e in replayed] == [type(e) for e in live]
    assert [e.model_dump() for e in replayed] == [e.model_dump() for e in live]


@pytest.mark.local_server
def test_what_came_back_is_usable(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    def app(recorder: Recorder) -> tuple[str, int, str]:
        with patched_litellm(recorder):
            said = responses(**ASK).output[0].content[0].text
            best = rerank(**RANK).results[0]["index"]
            chat = completion(
                model="openai/gpt-4o-mini",
                messages=[{"role": "user", "content": "Reply with the single word PONG."}],
            )
        return said, best, chat.choices[0].message.content

    live, replayed = twice(llmtivo, app)
    assert "PONG" in live[0]
    assert live[1] == 1
    assert "PONG" in live[2]
    assert replayed == live
    assert litellm.completion is completion
