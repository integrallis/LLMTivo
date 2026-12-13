"""The HTTP seam — provider SDKs used directly, whichever provider it is.

    from llmtivo.http import patched_http

    with patched_http(recorder):                          # any known LLM endpoint, on any host
        OpenAI().chat.completions.create(...)
    with patched_http(recorder, hosts=["gpu-box:8000"]):  # and everything else on this one

Nearly every SDK sends through `httpx`, or through `httpx2`, its continuation, which current OpenAI
and Anthropic releases use. Both are covered by patching one public method of each, `Client.send`.

The SDK itself parses the replayed bytes, so typed responses, `.parse()`, streaming helpers and
typed errors need nothing from this library. Each attempt is recorded, so a retry after a 429 is
replayed as one.

## Why this is not the HTTP-level recorder the README warns about

Those catch unrelated traffic and match on raw bytes. This takes only requests that ask a model
something (see [llmtivo.wire]), compares them by what they ask, and keeps the same order, tape and
fingerprints as every other seam. Used together with the LangChain or LiteLLM seam, a call is
recorded once, by the outer one.

It does not see what does not use httpx: Bedrock through boto3 (see [llmtivo.bedrock]), gRPC,
WebSockets, or a subprocess.
"""

from __future__ import annotations

import contextlib
import datetime
import importlib
import importlib.util
import json
from collections.abc import AsyncIterator, Iterable, Iterator
from typing import Any

from llmtivo.codec import AUTO, Codec
from llmtivo.modes import CassetteMiss, FingerprintDrift, Mode
from llmtivo.nesting import is_nested
from llmtivo.recorder import Recorder  # noqa: TC001 - part of the public signatures
from llmtivo.wire import (
    Splitter,
    decoded_headers,
    describe,
    head_of,
    is_streamed,
    may_ask,
    read_body,
    write_body,
    write_piece,
)

#: The libraries with a `Client` and an `AsyncClient` to patch. The second is the first, renamed.
_LIBRARIES = ("httpx", "httpx2")


class _Pieces:
    """A live streamed reply: its head, then each event. What the recorder sees, and records."""

    def __init__(self, response: Any) -> None:
        self._response = response
        self._pieces = self._read()

    def _read(self) -> Iterator[Any]:
        yield head_of(self._response)
        splitter = Splitter(self._response)
        for data in self._response.iter_bytes():
            yield from splitter.feed(data)
        yield from splitter.finish()

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        return next(self._pieces)

    def close(self) -> None:
        self._response.close()


class _AsyncPieces:
    """The async twin of `_Pieces`."""

    def __init__(self, response: Any) -> None:
        self._response = response
        self._pieces = self._read()

    async def _read(self) -> AsyncIterator[Any]:
        yield head_of(self._response)
        splitter = Splitter(self._response)
        async for data in self._response.aiter_bytes():
            for piece in splitter.feed(data):
                yield piece
        for piece in splitter.finish():
            yield piece

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    async def __anext__(self) -> Any:
        return await anext(self._pieces)

    async def aclose(self) -> None:
        await self._response.aclose()


class _Exchange:
    """One request, and how its reply is turned into data and back."""

    def __init__(self, library: Any, request: Any) -> None:
        self._library = library
        self._request = request
        #: The reply of a live call, for the headers that do not go on the tape.
        self._live: Any = None
        self.codec = Codec(self._encode, self._decode)

    def _encode(self, value: Any) -> Any:
        if isinstance(value, self._library.Response):
            value = {**head_of(value), **read_body(value.content)}
        return AUTO.encode(value)

    def _decode(self, payload: Any) -> Any:
        value = AUTO.decode(payload)
        if isinstance(value, dict) and "body" in value:
            return self._response(value, content=write_body(value["body"]))
        return value

    def _response(self, head: dict[str, Any], **body: Any) -> Any:
        headers = head["headers"] if self._live is None else decoded_headers(self._live)
        response = self._library.Response(
            head["status"], headers=[(k, v) for k, v in headers], request=self._request, **body
        )
        response.elapsed = datetime.timedelta()
        return response

    def received(self, response: Any) -> Any:
        """What to record of a live reply whose body is still to be read: all of it, or a stream."""
        self._live = response
        if is_streamed(response):
            return _Pieces(response)
        response.read()
        return self._response(head_of(response), content=response.content)

    async def areceived(self, response: Any) -> Any:
        """The async twin of `received`."""
        self._live = response
        if is_streamed(response):
            return _AsyncPieces(response)
        await response.aread()
        return self._response(head_of(response), content=response.content)

    def streamed(self, pieces: Any) -> Any:
        """A reply whose body is read from a recorded or recording stream."""
        head = next(pieces)

        class Body(self._library.SyncByteStream):  # type: ignore[misc,name-defined]
            def __iter__(self) -> Iterator[bytes]:
                return (write_piece(piece) for piece in pieces)

            def close(self) -> None:
                pieces.close()

        return self._response(head, stream=Body())

    async def astreamed(self, pieces: Any) -> Any:
        """The async twin of `streamed`."""
        head = await anext(pieces)

        class Body(self._library.AsyncByteStream):  # type: ignore[misc,name-defined]
            async def __aiter__(self) -> AsyncIterator[bytes]:
                async for piece in pieces:
                    yield write_piece(piece)

            async def aclose(self) -> None:
                await pieces.close()

        return self._response(head, stream=Body())


class _Watch:
    """What to record, and what has been refused."""

    def __init__(self, recorder: Recorder, hosts: Iterable[str]) -> None:
        self.recorder = recorder
        self.hosts = frozenset(hosts)
        self._refused: dict[str, Exception] = {}

    def wants(self, request: Any) -> bool:
        """Whether to look at a request: not while another seam is recording what it is part of."""
        recorder = self.recorder
        watching = recorder.mode is not Mode.OFF and not is_nested(recorder)
        return watching and may_ask(request, self.hosts)

    @contextlib.contextmanager
    def refusing(self, asked: dict[str, Any]) -> Iterator[None]:
        """Refuse a question once, however often it is asked again.

        To an SDK, an exception from its HTTP client is a lost connection, so it tries again. Those
        attempts are not further calls, and would hide the reason for the first refusal."""
        question = json.dumps(asked, sort_keys=True)
        if question in self._refused:
            raise self._refused[question]
        try:
            yield
        except (CassetteMiss, FingerprintDrift) as refusal:
            self._refused[question] = refusal
            raise

    @contextlib.contextmanager
    def surfacing(self) -> Iterator[None]:
        """Let a refusal out as itself rather than as the SDK's "Connection error"."""
        try:
            yield
        except Exception as exc:
            cause = exc.__cause__
            while cause is not None and cause not in self._refused.values():
                cause = cause.__cause__
            if cause is None:
                raise
            raise cause from None


def _sync_send(library: Any, original: Any, watch: _Watch) -> Any:
    def send(client: Any, request: Any, *, stream: bool = False, **options: Any) -> Any:
        asked = None
        if watch.wants(request):
            request.read()
            asked = describe(request, watch.hosts)
        if asked is None:
            return original(client, request, stream=stream, **options)
        exchange = _Exchange(library, request)
        with watch.refusing(asked):
            answer = watch.recorder.call(
                asked,
                lambda: exchange.received(original(client, request, stream=True, **options)),
                codec=exchange.codec,
            )
        response = answer if isinstance(answer, library.Response) else exchange.streamed(answer)
        if not stream:
            response.read()
        return response

    return send


def _async_send(library: Any, original: Any, watch: _Watch) -> Any:
    async def send(client: Any, request: Any, *, stream: bool = False, **options: Any) -> Any:
        asked = None
        if watch.wants(request):
            await request.aread()
            asked = describe(request, watch.hosts)
        if asked is None:
            return await original(client, request, stream=stream, **options)
        exchange = _Exchange(library, request)

        async def perform() -> Any:
            return await exchange.areceived(await original(client, request, stream=True, **options))

        with watch.refusing(asked):
            answer = await watch.recorder.acall(asked, perform, codec=exchange.codec)
        if isinstance(answer, library.Response):
            response = answer
        else:
            response = await exchange.astreamed(answer)
        if not stream:
            await response.aread()
        return response

    return send


@contextlib.contextmanager
def _replaced(owner: Any, name: str, value: Any) -> Iterator[None]:
    original = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, original)


def _installed(name: str) -> Any:
    """The module, or None. Found before it is imported, so a broken install is not hidden."""
    with contextlib.suppress(ModuleNotFoundError):  # its parent package is missing
        if importlib.util.find_spec(name) is not None:
            return importlib.import_module(name)
    return None


@contextlib.contextmanager
def patched_http(recorder: Recorder, *, hosts: Iterable[str] = ()) -> Iterator[Recorder]:
    """Route every model call made over `httpx` or `httpx2` through `recorder`.

    Known endpoints are recognised on any host. `hosts` adds servers on which EVERYTHING is
    recorded, as `"gpu-box:8000"`, or `"gpu-box"` for any port.

    Raises if neither library is installed, rather than record nothing in silence.
    """
    libraries = [library for name in _LIBRARIES if (library := _installed(name)) is not None]
    if not libraries:
        raise RuntimeError("neither httpx nor httpx2 is importable, so there is nothing to record")
    if any(getattr(lib.Client.send, "__llmtivo_patched__", False) for lib in libraries):
        raise RuntimeError("HTTP is already intercepted — a double patch would record calls twice")

    watch = _Watch(recorder, hosts)
    with contextlib.ExitStack() as stack:
        for library in libraries:
            for client, make in (
                (library.Client, _sync_send),
                (library.AsyncClient, _async_send),
            ):
                send = make(library, client.send, watch)
                send.__llmtivo_patched__ = True
                stack.enter_context(_replaced(client, "send", send))
        # Google's async client prefers aiohttp when that is installed, and would not be seen
        if hasattr(google := _installed("google.genai._api_client"), "has_aiohttp"):
            stack.enter_context(_replaced(google, "has_aiohttp", False))
        with watch.surfacing():
            yield recorder
        recorder.finish()
