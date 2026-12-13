"""What a recorded answer looks like to the code that asked.

A tape holds JSON; a caller expects what the live call gave it: a value, an exception, or a stream
that can be iterated, closed and abandoned. This is the translation, and it knows nothing about how
the answer was found.
"""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator, Callable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from llmtivo.errors import decode_error

if TYPE_CHECKING:
    from llmtivo.cassette import Interaction
    from llmtivo.codec import Codec


@dataclass(frozen=True)
class Outcome:
    """What a recorded call did: returned `value`, or raised `error` (for a stream, after it)."""

    value: Any
    error: Exception | None
    meta: dict[str, Any]

    def get(self) -> Any:
        """The value, or the error raised."""
        if self.error is not None:
            raise self.error
        return self.value


#: Turns a recorded outcome into what the caller receives, when that takes more than decoding it.
Replay = Callable[[Outcome], Any]


def closer(live: Any) -> Any:
    """The method that closes a live stream, if it has one."""
    return getattr(live, "aclose", None) or getattr(live, "close", None)


class Stream:
    """A streamed response: iterable, closable, and otherwise whatever the live object was.

    For a call that streams because of its ARGUMENTS (`create(stream=True)`), which returns an
    object rather than being a generator."""

    def __init__(
        self, chunks: Iterator[Any], live: Any = None, abandon: Callable[[], bool] | None = None
    ) -> None:
        self._chunks = chunks
        self._live = live
        self._abandon = abandon

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        return next(self._chunks)

    def __enter__(self) -> Stream:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._chunks.close()  # type: ignore[attr-defined]
        # a generator that never started runs none of its own clean-up
        if self._abandon and self._abandon() and callable(close := closer(self._live)):
            close()

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or self._live is None:
            raise AttributeError(f"a recorded stream has no {name!r}")
        return getattr(self._live, name)


class AsyncStream:
    """The async twin of [Stream][llmtivo.replies.Stream]."""

    def __init__(
        self,
        chunks: AsyncIterator[Any],
        live: Any = None,
        abandon: Callable[[], bool] | None = None,
    ) -> None:
        self._chunks = chunks
        self._live = live
        self._abandon = abandon

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    async def __anext__(self) -> Any:
        return await self._chunks.__anext__()

    async def __aenter__(self) -> AsyncStream:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    async def close(self) -> None:
        await self._chunks.aclose()  # type: ignore[attr-defined]
        if (
            self._abandon
            and self._abandon()
            and callable(close := closer(self._live))
            and inspect.isawaitable(closing := close())
        ):
            await closing

    aclose = close

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or self._live is None:
            raise AttributeError(f"a recorded stream has no {name!r}")
        return getattr(self._live, name)


def outcome_of(item: Interaction, codec: Codec) -> Outcome:
    """What `item` recorded, rebuilt."""
    error = None if item.error is None else decode_error(item.error)
    if item.meta.get("stream"):
        value: Any = [codec.decode(chunk) for chunk in item.response]
    else:
        value = None if item.error is not None else codec.decode(item.response)
    return Outcome(value, error, item.meta)


def reply(outcome: Outcome) -> Any:
    """The caller's answer: a stream if the call returned one, otherwise the value or the error."""
    if outcome.meta.get("returned") == "sync":
        return Stream(play(outcome))
    if outcome.meta.get("returned") == "async":
        return AsyncStream(aplay(outcome))
    return outcome.get()


def as_stream(outcome: Outcome) -> Outcome:
    """A stream answered by a recording of a plain call is a stream of one."""
    if outcome.meta.get("stream") or isinstance(outcome.value, list):
        return outcome
    chunks = [] if outcome.value is None else [outcome.value]
    return Outcome(chunks, outcome.error, outcome.meta)


def play(outcome: Outcome) -> Iterator[Any]:
    """The recorded chunks, then the recorded error if the stream broke."""
    yield from outcome.value
    if outcome.error is not None:
        raise outcome.error


async def aplay(outcome: Outcome) -> AsyncIterator[Any]:
    for chunk in outcome.value:
        yield chunk
    if outcome.error is not None:
        raise outcome.error
