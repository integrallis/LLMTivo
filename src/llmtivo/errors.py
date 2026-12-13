"""Putting a provider's failure on the tape, and raising it again.

A rate limit the application recovers from is part of what happened: without it on the tape, the
run that recorded cleanly cannot be replayed, and retry and fallback logic cannot be tested at all.
"""

from __future__ import annotations

import contextlib
import importlib
from types import FunctionType
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from llmtivo.codec import UnrecordableResponse, decode, encode, path_of, resolve

#: Response headers worth keeping: the ones retry logic reads. The rest can identify an account.
_HEADERS = ("retry-after", "retry-after-ms", "content-type", "x-request-id", "request-id")


class ReplayedError(RuntimeError):
    """Stands in for a recorded exception whose own type could not be rebuilt."""


def is_control_flow(error: BaseException) -> bool:
    """LangGraph raises to PAUSE a graph. That is not a failure, and not something to record."""
    return any(cls.__name__ == "GraphBubbleUp" for cls in type(error).__mro__)


def _is_http_response(value: Any) -> bool:
    cls = type(value)
    return cls.__name__ == "Response" and cls.__module__.split(".")[0] in ("httpx", "httpx2")


def _encode_http(response: Any) -> dict[str, Any]:
    request = getattr(response, "_request", None)
    url = urlsplit(str(request.url)) if request is not None else urlsplit("")
    try:
        text = response.text
    except Exception:  # a streamed body that was never read
        text = ""
    return {
        "library": type(response).__module__.split(".")[0],
        "status": response.status_code,
        "headers": {k: response.headers[k] for k in _HEADERS if k in response.headers},
        "text": text,
        "method": getattr(request, "method", "POST"),
        "url": urlunsplit((url.scheme, url.netloc.rpartition("@")[2], url.path, "", "")),
    }


def _decode_http(data: dict[str, Any]) -> Any:
    try:
        library = importlib.import_module(data["library"])
    except ImportError:
        return None
    return library.Response(
        data["status"],
        headers={k: v for k, v in data["headers"].items() if k != "content-encoding"},
        text=data["text"],
        request=library.Request(data["method"], data["url"] or "http://recorded"),
    )


def _is_native(cls: type) -> bool:
    """Whether it keeps its state in C, as the built-in exceptions do: `OSError.filename`,
    `UnicodeDecodeError.start`. Only its constructor can set that, and what it takes is known."""
    return not isinstance(getattr(cls, "__init__", None), FunctionType)


def encode_error(error: BaseException) -> dict[str, Any]:
    """Everything about `error` that survives JSON."""
    attributes: dict[str, Any] = {}
    http: dict[str, Any] = {}
    for name, value in vars(error).items():
        if _is_http_response(value):
            http[name] = _encode_http(value)
            continue
        try:
            attributes[name] = encode(value)
        except UnrecordableResponse:
            continue  # a live client or request object: not something a handler can need on replay
    try:
        # not `error.args`, which for an OSError leaves out the file it was about
        args = encode(list(error.__reduce__()[1]) if _is_native(type(error)) else list(error.args))
    except UnrecordableResponse:
        args = [str(error)]
    return {
        "type": path_of(type(error)),
        "message": str(error),
        "args": args,
        "attributes": attributes,
        "http": http,
    }


def decode_error(data: dict[str, Any]) -> Exception:
    """The recorded exception, as its own type so the application's `except` still catches it.

    Built without `__init__` when that is the library's own, since its signature could be anything."""
    message = str(data["message"])
    # whatever its constructor objects to, the stand-in still says what it was
    with contextlib.suppress(Exception):
        error = _rebuild(data)
        if str(error) == message:
            return error
    return ReplayedError(f"{data['type']}: {message}")


def _rebuild(data: dict[str, Any]) -> Exception:
    cls = resolve(data["type"])
    if not (isinstance(cls, type) and issubclass(cls, Exception)):
        raise TypeError(data["type"])
    args = decode(data["args"])
    if _is_native(cls):
        error = cls(*args)
    else:
        error = cls.__new__(cls, *args)
        error.args = tuple(args)
    for name, value in data["attributes"].items():
        setattr(error, name, decode(value))
    for name, response in data["http"].items():
        setattr(error, name, _decode_http(response))
    return error
