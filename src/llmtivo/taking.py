"""Putting a live call on the tape: what it was asked, and however it ended.

A call can end in a value, an error, or a stream that finishes, breaks or is simply dropped. Each is
recorded exactly once, redacted on the way in.
"""

from __future__ import annotations

import contextlib
import inspect
import io
import threading
import time
from collections.abc import AsyncIterator, Iterator
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from llmtivo.cassette import SCHEMA, Interaction
from llmtivo.codec import Codec, UnrecordableResponse
from llmtivo.errors import encode_error, is_control_flow
from llmtivo.keys import VERSION
from llmtivo.nesting import serving
from llmtivo.replies import AsyncStream, Stream, closer

if TYPE_CHECKING:
    from llmtivo.playback import Decision, Playback
    from llmtivo.redact import Redactor


class Take:
    """One call being recorded: what it was asked, when it started, and what it has said so far."""

    def __init__(
        self,
        decision: Decision,
        codec: Codec,
        notes: dict[str, Any] | None,
        owner: Any,
        local: bool,
    ) -> None:
        self.ordinal = decision.ordinal
        self.asked = decision.asked
        self.codec = codec
        self.notes = {} if notes is None else notes
        self.started = time.perf_counter()
        self.chunks: list[Any] = []
        #: Whether a stream's outcome is on the tape yet, which happens exactly once.
        self.settled = False
        self._owner = owner
        self._local = local

    def performing(self) -> contextlib.AbstractContextManager[None]:
        """Calls made while performing this one are part of it, and not recorded separately.

        Except a LOCAL tool's. It runs again on replay, so the model calls it makes have to be on
        the tape in their own right or they would reach the provider."""
        return contextlib.nullcontext() if self._local else serving(self._owner)

    def keep(self, chunk: Any) -> None:
        """Remember one chunk of a stream."""
        self.chunks.append(self.codec.encode(chunk))

    def encode(self, response: Any) -> Any:
        """`response` as the tape will hold it, or an error that says whose it was."""
        try:
            return self.codec.encode(response)
        except UnrecordableResponse as unrecordable:
            if self._local:
                return repr(response)  # never served: a local tool runs again on replay
            tool = self.asked.request.get("tool")
            raise UnrecordableResponse(
                f"{f'tool {tool!r}' if tool else 'this call'} returned something a tape cannot "
                f"hold: {unrecordable}. Pass a codec, or name the tool in local_tools if it is "
                f"cheap and deterministic."
            ) from unrecordable


class Writer:
    """Records takes through one [Playback][llmtivo.playback.Playback]."""

    def __init__(self, playback: Playback, redactor: Redactor) -> None:
        self._playback = playback
        self._redactor = redactor
        self._lock = threading.Lock()
        #: Streams begun and not yet on the tape.
        self._streaming: dict[int, Take] = {}

    def value(self, take: Take, response: Any) -> None:
        """The call returned."""
        self._write(take, take.encode(response))

    def failure(self, take: Take, error: Exception) -> None:
        """The call raised."""
        if not is_control_flow(error):
            self._write(take, None, error)

    def _write(self, take: Take, response: Any, error: Exception | None = None) -> None:
        request, redactor = take.asked.request, self._redactor
        streamed = bool(take.notes.get("stream"))
        notes = {k: redactor.chunks(v) if k == "chunks" else v for k, v in take.notes.items()}
        self._playback.add(
            Interaction(
                ordinal=take.ordinal,
                fingerprint=take.asked.fingerprint,
                request=redactor.request(_storable(request)),
                response=redactor.chunks(response) if streamed else redactor.value(response),
                model=redactor.text(str(request.get("model", ""))),
                recorded_at=datetime.now(UTC).isoformat(timespec="seconds"),
                latency_ms=round((time.perf_counter() - take.started) * 1000, 1),
                meta=redactor.value(notes),
                error=None if error is None else redactor.value(encode_error(error)),
                schema=SCHEMA,
                fp=VERSION,
            )
        )

    # ---- streams -------------------------------------------------------------------------

    def returned(self, take: Take, response: Any, *, prefer: str) -> Any:
        """Record what a plain call returned, which may itself turn out to be a stream.

        `prefer` is the kind to try first: an async client's stream can offer both."""
        kinds = {"sync": "__next__", "async": "__anext__"}
        for kind in sorted(kinds, key=lambda k: k != prefer):
            if hasattr(type(response), kinds[kind]) and not isinstance(response, io.IOBase):
                # it has to come back as one on replay too
                take.notes["returned"] = kind
                self.begin(take)
                abandon = lambda: self._settle(take, None, finished=False)
                if kind == "sync":
                    return Stream(self.tee(take, response), response, abandon)
                return AsyncStream(self.atee(take, response), response, abandon)
        self.value(take, response)
        return response

    def begin(self, take: Take) -> None:
        """Remember a stream from the moment it is handed out, so that one which is never read, or
        never finished, is still recorded."""
        with self._lock:
            self._streaming[take.ordinal] = take

    def settle_all(self) -> None:
        """Record every stream still open, as far as it got."""
        for take in list(self._streaming.values()):
            self._settle(take, None, finished=False)

    def _settle(self, take: Take, error: Exception | None, *, finished: bool) -> bool:
        """Record a stream's outcome. False when that had already been done."""
        with self._lock:
            if take.settled:
                return False
            take.settled = True
            self._streaming.pop(take.ordinal, None)
        take.notes["stream"] = True
        if not finished and error is None:
            # the consumer stopped early. The tape is an account of the run, so it holds what was
            # consumed, and says that this is not all the provider had to say
            take.notes["abandoned"] = True
        self._write(take, take.chunks, error)
        return True

    def tee(self, take: Take, source: Iterator[Any]) -> Iterator[Any]:
        """Yield a live stream through, recording it when it ends — however it ends."""
        error: Exception | None = None
        finished = False
        try:
            while True:
                try:
                    with take.performing():
                        chunk = next(source)
                except StopIteration:
                    finished = True
                    return
                take.keep(chunk)
                yield chunk
        except Exception as exc:
            error = exc
            raise
        finally:
            if not finished and error is None and callable(close := getattr(source, "close", None)):
                close()
            self._settle(take, error, finished=finished)

    async def atee(self, take: Take, source: AsyncIterator[Any]) -> AsyncIterator[Any]:
        """The async twin of `tee`."""
        error: Exception | None = None
        finished = False
        try:
            while True:
                try:
                    with take.performing():
                        chunk = await source.__anext__()
                except StopAsyncIteration:
                    finished = True
                    return
                take.keep(chunk)
                yield chunk
        except Exception as exc:
            error = exc
            raise
        finally:
            self._settle(take, error, finished=finished)
            if not finished and error is None:
                await aclose(source)


async def aclose(live: Any) -> None:
    """Close an async stream, whichever way its library spells that."""
    if callable(close := closer(live)) and inspect.isawaitable(closing := close()):
        await closing


def _storable(request: dict[str, Any]) -> dict[str, Any]:
    """A JSON-safe view of a request. Never worth failing a recording over."""
    out: dict[str, Any] = {}
    for key, value in request.items():
        try:
            out[str(key)] = _plain(value)
        except Exception:
            out[str(key)] = repr(value)
    return out


def _plain(value: Any) -> Any:
    """A JSON-safe view of a nested value, preserving message shape."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if hasattr(value, "content") and hasattr(value, "type"):  # a LangChain message
        message = {"role": str(value.type), "content": _plain(value.content)}
        calls = getattr(value, "tool_calls", None)
        return {**message, "tool_calls": _plain(calls)} if calls else message
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return str(value)
