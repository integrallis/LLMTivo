"""Replaying a LangChain chat model call so that nothing can tell.

## Why replay runs LangChain's own machinery

A chat model call is more than its return value: it fires callbacks, and token usage, tracing and
LangGraph's `stream_mode="messages"` are all built on them. Handing back the recorded message
without them made a replayed graph stream nothing. So a replayed call goes through the real
`invoke`/`stream`, on a copy of the model whose provider methods read from the tape instead.
"""

from __future__ import annotations

import copy
import inspect
import json
from collections.abc import Iterator
from typing import Any

from llmtivo.codec import decode, encode
from llmtivo.intercept import Seam
from llmtivo.recorder import Outcome  # noqa: TC001 - part of the public signatures


def _capture(config: Any, chunks: list[Any]) -> Any:
    """`config`, also listening for the tokens of a call that streams INSIDE `invoke`.

    LangGraph asks for that by attaching a callback. Only the finished message is returned, so
    without this the tape would not know there had been tokens at all."""
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.runnables.config import ensure_config, merge_configs

    class Tokens(BaseCallbackHandler):
        run_inline = True  # in order, on the loop that produced them

        def on_llm_new_token(self, token: Any, *, chunk: Any = None, **_kwargs: Any) -> None:
            if (message := getattr(chunk, "message", None)) is not None:
                chunks.append(encode(message))

    # `ensure_config` first: the caller's callbacks may be inherited from the context, and a config
    # passed explicitly would otherwise replace them
    return merge_configs(ensure_config(config), {"callbacks": [Tokens()]})


def _as_chunk(message: Any) -> Any:
    """A whole message as a stream of one chunk."""
    from langchain_core.messages import AIMessageChunk, BaseMessageChunk

    if isinstance(message, BaseMessageChunk):
        return message.model_copy()  # LangChain writes to the chunks it is given
    calls: list[Any] = [
        {"name": c["name"], "args": json.dumps(c["args"]), "id": c["id"], "index": i}
        for i, c in enumerate(message.tool_calls)
    ]
    return AIMessageChunk(
        content=message.content,
        additional_kwargs=message.additional_kwargs,
        response_metadata=message.response_metadata,
        usage_metadata=message.usage_metadata,
        id=message.id,
        tool_call_chunks=calls,
    )


def _from_tape(model: Any, message: Any, chunks: list[Any], error: Exception | None) -> Any:
    """A copy of `model` that answers from the tape, with everything else about it unchanged."""
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

    def generate(_messages: Any, stop: Any = None, run_manager: Any = None, **_kw: Any) -> Any:
        if error is not None:
            raise error
        usage = message.response_metadata if "token_usage" in message.response_metadata else None
        return ChatResult(
            generations=[ChatGeneration(message=message.model_copy())],
            llm_output=None if usage is None else dict(usage),
        )

    async def agenerate(*args: Any, **kwargs: Any) -> Any:
        return generate(*args, **kwargs)

    def stream(*_args: Any, **_kwargs: Any) -> Iterator[Any]:
        for chunk in chunks:
            yield ChatGenerationChunk(message=_as_chunk(chunk))
        if error is not None:
            raise error

    async def astream(*_args: Any, **_kwargs: Any) -> Any:
        for chunk in stream():
            yield chunk

    stand_in = copy.copy(model)
    # into `__dict__`: these shadow the class's methods, which pydantic would not let us assign
    vars(stand_in).update(
        _generate=generate,
        _agenerate=agenerate,
        _stream=stream,
        _astream=astream,
        # a provider's own event stream would bypass the four above and reach the network
        _stream_chat_model_events=None,
        _astream_chat_model_events=None,
        cache=False,
        rate_limiter=None,
        # a stream cut short was recorded as the error it raised. What counts as a finished one
        # varies by release, and a tape may be older than the one asking
        require_finish_signal=False,
    )
    return stand_in


class ChatSeam(Seam):
    """`invoke` and `ainvoke`: record the tokens heard on the way, and fire callbacks on replay."""

    def before(
        self, args: tuple[Any, ...], kwargs: dict[str, Any], notes: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """Listen for tokens while the live call runs."""
        notes["chunks"] = []
        if len(args) > 1:
            return (args[0], _capture(args[1], notes["chunks"]), *args[2:]), kwargs
        return args, {**kwargs, "config": _capture(kwargs.get("config"), notes["chunks"])}

    @staticmethod
    def replay(
        original: Any, instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any], out: Outcome
    ) -> Any:
        """The recorded message, after a real `invoke` whose provider methods read the tape."""
        chunks = [decode(c) for c in out.meta.get("chunks") or []] or [out.value]
        if out.error is not None and out.value is None:
            chunks = [c for c in chunks if c is not None]
        stand_in = _from_tape(instance, out.value, chunks, out.error)
        answer = original(stand_in, *args, **kwargs)
        if not hasattr(answer, "__await__"):
            # the RECORDED message, not LangChain's reconstruction of it
            return out.get()

        async def finish() -> Any:
            await answer
            return out.get()

        return finish()


class ChatStreamSeam(Seam):
    """`stream` and `astream`: the recorded chunks, with the callbacks of a live stream."""

    @staticmethod
    def replay(
        original: Any, instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any], out: Outcome
    ) -> Any:
        """The recorded chunks, alongside a real `stream` that announces each one."""
        whole = out.value[-1] if out.value else None
        stand_in = _from_tape(instance, whole, out.value, out.error)
        running = original(stand_in, *args, **kwargs)
        return (
            _alongside_async(running, out)
            if hasattr(running, "__anext__")
            else _alongside(running, out)
        )


def _text_from_tape(model: Any, texts: list[str], error: Exception | None) -> Any:
    """A copy of a text-completion `model` that answers from the tape. See `_from_tape`."""
    from langchain_core.outputs import Generation, GenerationChunk, LLMResult

    def generate(prompts: Any, *_args: Any, **_kwargs: Any) -> Any:
        if error is not None:
            raise error
        # a stream of a model that cannot stream is one whole answer
        answers = texts if len(prompts) == len(texts) else ["".join(texts)]
        return LLMResult(generations=[[Generation(text=text)] for text in answers])

    async def agenerate(*args: Any, **kwargs: Any) -> Any:
        return generate(*args, **kwargs)

    def stream(
        _prompt: Any, stop: Any = None, run_manager: Any = None, **_kw: Any
    ) -> Iterator[Any]:
        for text in texts:
            chunk = GenerationChunk(text=text)
            if run_manager:
                run_manager.on_llm_new_token(text, chunk=chunk)
            yield chunk
        if error is not None:
            raise error

    async def astream(_prompt: Any, stop: Any = None, run_manager: Any = None, **_kw: Any) -> Any:
        for text in texts:
            chunk = GenerationChunk(text=text)
            if run_manager:
                await run_manager.on_llm_new_token(text, chunk=chunk)
            yield chunk
        if error is not None:
            raise error

    stand_in = copy.copy(model)
    vars(stand_in).update(
        _generate=generate, _agenerate=agenerate, _stream=stream, _astream=astream, cache=False
    )
    return stand_in


class TextSeam(Seam):
    """`invoke` and `batch` of a text-completion model."""

    @staticmethod
    def replay(
        original: Any, instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any], out: Outcome
    ) -> Any:
        """The recorded text, from a real call whose provider methods read the tape."""
        texts = out.value if isinstance(out.value, list) else [out.value]
        if any(not isinstance(text, str) for text in texts) and out.error is None:
            return _ready(original, out)  # `return_exceptions=True` gave back an error
        return original(_text_from_tape(instance, texts, out.error), *args, **kwargs)


def _ready(original: Any, out: Outcome) -> Any:
    """The recorded value as it is, awaitable if the caller is going to await it."""

    async def later() -> Any:
        return out.get()

    return later() if inspect.iscoroutinefunction(inspect.unwrap(original)) else out.get()


class TextStreamSeam(Seam):
    """`stream` of a text-completion model."""

    @staticmethod
    def replay(
        original: Any, instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any], out: Outcome
    ) -> Any:
        """The recorded pieces, announced as a live stream announces them."""
        stand_in = _text_from_tape(instance, out.value, out.error)
        return original(stand_in, *args, **kwargs)


def _alongside(running: Iterator[Any], out: Outcome) -> Iterator[Any]:
    """The recorded chunks, each yielded as LangChain announces it."""
    try:
        for chunk in out.value:
            next(running, None)
            yield chunk
        for _ in running:  # lets it finish: `on_llm_end`, or the recorded error
            pass
        if out.error is not None:
            raise out.error
    finally:
        running.close()  # type: ignore[attr-defined]


async def _alongside_async(running: Any, out: Outcome) -> Any:
    try:
        for chunk in out.value:
            await anext(running, None)
            yield chunk
        async for _ in running:
            pass
        if out.error is not None:
            raise out.error
    finally:
        await running.aclose()
