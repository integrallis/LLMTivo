"""#26: each provider's own SDK, used directly, sync and async, streamed and not."""

from __future__ import annotations

import asyncio
from typing import Any

import anthropic
import httpx
import openai
import pytest
from google import genai
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from llmtivo import FingerprintDrift, Recorder
from llmtivo.http import patched_http
from llmtivo.langchain import patched_langchain

from .conftest import OLLAMA, OLLAMA_MODEL, replay_of, requires, twice

PONG: list[Any] = [{"role": "user", "content": "Reply with the single word PONG."}]
GPT, CLAUDE, GEMINI = "gpt-4o-mini", "claude-haiku-5-5", "gemini-2.5-flash"


class Answer(BaseModel):
    word: str


# ---- OpenAI ------------------------------------------------------------------------------


def openai_chat() -> Any:
    return openai.OpenAI().chat.completions.create(model=GPT, messages=PONG)


async def openai_chat_async() -> Any:
    async with openai.AsyncOpenAI() as client:
        return await client.chat.completions.create(model=GPT, messages=PONG)


def openai_chat_stream() -> Any:
    return list(openai.OpenAI().chat.completions.create(model=GPT, messages=PONG, stream=True))


async def openai_chat_stream_async() -> Any:
    async with openai.AsyncOpenAI() as client:
        stream = await client.chat.completions.create(model=GPT, messages=PONG, stream=True)
        return [chunk async for chunk in stream]


def openai_parse() -> Any:
    reply = openai.OpenAI().chat.completions.parse(model=GPT, messages=PONG, response_format=Answer)
    assert isinstance(reply.choices[0].message.parsed, Answer)
    return reply


def openai_responses() -> Any:
    return openai.OpenAI().responses.create(model=GPT, input=PONG)


def openai_responses_stream() -> Any:
    with openai.OpenAI().responses.stream(model=GPT, input=PONG) as stream:
        return [*stream, stream.get_final_response()]


def openai_embeddings() -> Any:
    return openai.OpenAI().embeddings.create(model="text-embedding-3-small", input=["a cat"])


# ---- Anthropic ---------------------------------------------------------------------------


def anthropic_messages() -> Any:
    return anthropic.Anthropic().messages.create(model=CLAUDE, messages=PONG, max_tokens=16)


def anthropic_stream() -> Any:
    with anthropic.Anthropic().messages.stream(
        model=CLAUDE, messages=PONG, max_tokens=16
    ) as stream:
        return ["".join(stream.text_stream), stream.get_final_message()]


async def anthropic_stream_async() -> Any:
    async with (
        anthropic.AsyncAnthropic() as client,
        client.messages.stream(model=CLAUDE, messages=PONG, max_tokens=16) as stream,
    ):
        return [event async for event in stream]


# ---- Gemini ------------------------------------------------------------------------------


def gemini() -> Any:
    client = genai.Client()  # kept: the client closes its connections when it is collected
    return client.models.generate_content(model=GEMINI, contents="Reply only with PONG.")


async def gemini_async() -> Any:
    client = genai.Client()
    return await client.aio.models.generate_content(model=GEMINI, contents="Reply only with PONG.")


def gemini_stream() -> Any:
    client = genai.Client()
    return list(
        client.models.generate_content_stream(model=GEMINI, contents="Reply only with PONG.")
    )


async def gemini_stream_async() -> Any:
    client = genai.Client()
    stream = await client.aio.models.generate_content_stream(
        model=GEMINI, contents="Reply only with PONG."
    )
    return [chunk async for chunk in stream]


# ---- a local OpenAI-compatible server, and its native API --------------------------------


def compatible() -> Any:
    client = openai.OpenAI(base_url=f"{OLLAMA}/v1", api_key="unused")
    return client.chat.completions.create(model=OLLAMA_MODEL, messages=PONG)


def ollama_native_stream() -> Any:
    body = {"model": OLLAMA_MODEL, "messages": PONG, "options": {"temperature": 0}}
    with httpx.stream("POST", f"{OLLAMA}/api/chat", json=body, timeout=120) as reply:
        return list(map(str.strip, reply.iter_lines()))


KEYS = {
    openai_chat: "OPENAI_API_KEY",
    openai_chat_async: "OPENAI_API_KEY",
    openai_chat_stream: "OPENAI_API_KEY",
    openai_chat_stream_async: "OPENAI_API_KEY",
    openai_parse: "OPENAI_API_KEY",
    openai_responses: "OPENAI_API_KEY",
    openai_responses_stream: "OPENAI_API_KEY",
    openai_embeddings: "OPENAI_API_KEY",
    anthropic_messages: "ANTHROPIC_API_KEY",
    anthropic_stream: "ANTHROPIC_API_KEY",
    anthropic_stream_async: "ANTHROPIC_API_KEY",
    gemini: "GEMINI_API_KEY",
    gemini_async: "GEMINI_API_KEY",
    gemini_stream: "GEMINI_API_KEY",
    gemini_stream_async: "GEMINI_API_KEY",
    compatible: None,
    ollama_native_stream: None,
}


def plain(value: Any) -> Any:
    """An SDK's answer by its fields, without the transport details some SDKs attach."""
    if isinstance(value, list):
        return [plain(v) for v in value]
    if isinstance(value, BaseModel):
        return type(value), value.model_dump(exclude={"sdk_http_response"})
    return value


@pytest.mark.parametrize(
    "app",
    [
        pytest.param(app, marks=() if key else pytest.mark.local_server, id=app.__name__)
        for app, key in KEYS.items()
    ],
)
def test_a_native_sdk_replays(llmtivo, recording, app):
    if recording and KEYS[app]:
        requires(KEYS[app])

    def run(recorder: Recorder) -> Any:
        with patched_http(recorder):
            return asyncio.run(app()) if asyncio.iscoroutinefunction(app) else app()

    live, replayed = twice(llmtivo, run)
    assert plain(replayed) == plain(live)
    assert llmtivo.stats.total == 1
    if isinstance(live, list):
        assert len(live) > 1


def test_a_typed_error_replays_and_so_does_the_recovery(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    def app(recorder: Recorder) -> tuple[str, str | None]:
        client = openai.OpenAI()
        with patched_http(recorder):
            with pytest.raises(openai.NotFoundError) as missing:
                client.chat.completions.create(model="no-such-model", messages=PONG)
            answer = client.chat.completions.create(model=GPT, messages=PONG)
        return missing.value.code or "", answer.choices[0].message.content

    live, replayed = twice(llmtivo, app)
    assert live[0] == "model_not_found"
    assert replayed == live


def test_a_tool_calling_loop_replays_and_a_changed_system_prompt_drifts(llmtivo, recording):
    if recording:
        requires("ANTHROPIC_API_KEY")

    def app(recorder: Recorder, system: str = "Use the tool. Then answer in one word.") -> str:
        tool: Any = {
            "name": "weather",
            "description": "Today's weather in a city.",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}},
        }
        messages: list[Any] = [{"role": "user", "content": "Is it raining in Oslo?"}]
        with patched_http(recorder):
            client = anthropic.Anthropic()
            for _ in range(3):
                reply = client.messages.create(
                    model=CLAUDE, max_tokens=256, system=system, tools=[tool], messages=messages
                )
                calls = [block for block in reply.content if block.type == "tool_use"]
                if not calls:
                    break
                messages += [
                    {"role": "assistant", "content": reply.content},
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": c.id, "content": "Heavy rain"}
                            for c in calls
                        ],
                    },
                ]
        return reply.content[0].text

    live, replayed = twice(llmtivo, app)
    assert replayed == live
    assert llmtivo.stats.total == 2
    with pytest.raises(FingerprintDrift, match="system"):
        app(replay_of(llmtivo), system="Answer in French.")


def test_a_call_through_langchain_as_well_is_recorded_once(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    def app(recorder: Recorder) -> tuple[Any, ...]:
        with patched_langchain(recorder), patched_http(recorder):
            chain = ChatOpenAI(model=GPT).invoke("Reply with the single word PONG.").content
            direct = openai.OpenAI().chat.completions.create(model=GPT, messages=PONG)
        return chain, direct.choices[0].message.content

    live, replayed = twice(llmtivo, app)
    assert replayed == live
    assert llmtivo.stats.total == 2


def test_no_credential_reaches_the_tape(llmtivo, recording):
    """Gemini's key travels in a header or the URL, OpenAI's and Anthropic's in headers."""
    if recording:
        requires("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "GEMINI_API_KEY")

    def app(recorder: Recorder) -> None:
        with patched_http(recorder):
            openai_chat()
            anthropic_messages()
            gemini()

    twice(llmtivo, app)
    for item in llmtivo.recorder.cassette.load():
        assert not {"authorization", "x-api-key", "x-goog-api-key", "headers"} & set(item.request)
        assert "?" not in item.request["api_base"]
        names = {name.lower() for name, _ in item.response["headers"]}
        assert not names & {"set-cookie", "openai-organization", "anthropic-organization-id"}
