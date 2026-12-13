"""The Bedrock seam — models called through boto3.

    from llmtivo.bedrock import patched_bedrock

    with patched_bedrock(recorder):
        boto3.client("bedrock-runtime").converse(modelId=..., messages=[...])

boto3 has an HTTP stack of its own, so [llmtivo.http] does not see it. Every operation of every
client goes through one botocore method, which is handed the operation's name and its parameters
before they are serialised, and that is what is patched. Only the Bedrock runtime services are
recorded: S3, DynamoDB and the rest go through untouched.

No AWS credentials are needed to replay. `aioboto3` is not covered: it replaces that method.
"""

from __future__ import annotations

import contextlib
import io
from collections.abc import Iterator
from typing import Any

from llmtivo.codec import AUTO
from llmtivo.modes import Mode
from llmtivo.nesting import is_nested
from llmtivo.recorder import Recorder  # noqa: TC001 - part of the public signatures
from llmtivo.wire import read_body, write_body

#: The services that answer with a model.
_SERVICES = frozenset({"bedrock-runtime", "bedrock-agent-runtime"})

#: The metadata worth keeping. The HTTP headers are new every time.
_METADATA = ("RequestId", "HTTPStatusCode", "RetryAttempts")

#: Holds JSON that was bytes, opened so that a secret in it can be recognised.
_OPENED = "json_bytes"


def bedrock_request(operation: str, params: dict[str, Any]) -> dict[str, Any]:
    """The request dict for one Bedrock operation."""
    given = dict(params)
    request: dict[str, Any] = {"model": str(given.pop("modelId", "")), "endpoint": operation}
    body = given.pop("body", None)
    if isinstance(body, (bytes, bytearray, str)):  # InvokeModel: the question is JSON inside
        raw = body.encode("utf-8") if isinstance(body, str) else bytes(body)
        opened = read_body(raw)["body"]
        given |= opened if isinstance(opened, dict) else {"body": opened}
    if isinstance(offered := given.pop("toolConfig", None), dict):
        tools = offered.get("tools") or []
        given["tools"] = [tool.get("toolSpec", tool) for tool in tools]
        given["toolChoice"] = offered.get("toolChoice")
    return request | given


def _open(value: Any) -> Any:
    """`value` with every byte string that holds JSON read."""
    if isinstance(value, dict):
        return {k: _open(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_open(v) for v in value]
    if isinstance(value, bytes) and not isinstance(body := read_body(value)["body"], (bytes, str)):
        return {_OPENED: body}
    return value


def _shut(value: Any) -> Any:
    """The inverse of `_open`."""
    if isinstance(value, dict):
        if value.keys() == {_OPENED}:
            return write_body(value[_OPENED])
        return {k: _shut(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_shut(v) for v in value]
    return value


class _Events:
    """A live event stream: the reply it came in, then each event."""

    def __init__(self, reply: dict[str, Any], field: str) -> None:
        self._stream = reply[field]
        head = {"field": field, "reply": {k: v for k, v in reply.items() if k != field}}
        self._events = self._read(head)

    def _read(self, head: dict[str, Any]) -> Iterator[Any]:
        yield head
        for event in self._stream:
            yield _open(event)

    def __iter__(self) -> Iterator[Any]:
        return self

    def __next__(self) -> Any:
        return next(self._events)

    def close(self) -> None:
        self._stream.close()


def _received(reply: dict[str, Any]) -> Any:
    """What to record of a live reply: data, or a stream when part of it is still to come."""
    from botocore.eventstream import EventStream
    from botocore.response import StreamingBody

    kept = {k: v for k, v in reply.get("ResponseMetadata", {}).items() if k in _METADATA}
    reply = {**reply, "ResponseMetadata": {**kept, "HTTPHeaders": {}}}
    for field, value in reply.items():
        if isinstance(value, EventStream):
            return _Events(reply, field)
        if isinstance(value, StreamingBody):
            rest = {k: v for k, v in reply.items() if k != field}
            return {"reply": _open(rest), "field": field, "body": read_body(value.read())["body"]}
    return {"reply": _open(reply)}


def _answer(client: Any, operation: str, recorded: Any) -> Any:
    """What the caller gets: the same for a live call and a replayed one."""
    from botocore.eventstream import EventStream
    from botocore.response import StreamingBody

    if not isinstance(recorded, dict):
        head = next(recorded)

        class Replayed(EventStream):  # type: ignore[misc]
            def __init__(self) -> None:
                """Not the parent's, which wants a connection."""

            def __iter__(self) -> Iterator[Any]:
                return (_shut(event) for event in recorded)

            def close(self) -> None:
                recorded.close()

        return {**_shut(head["reply"]), head["field"]: Replayed()}

    if "error" in recorded:
        code = recorded["error"].get("Error", {}).get("Code")
        # the class `except client.exceptions.ThrottlingException` names is made for each client
        raise client.exceptions.from_code(code)(recorded["error"], operation)
    reply = _shut(recorded["reply"])
    if "field" in recorded:
        body = write_body(recorded["body"])
        reply[recorded["field"]] = StreamingBody(io.BytesIO(body), len(body))
    return reply


@contextlib.contextmanager
def patched_bedrock(recorder: Recorder) -> Iterator[Recorder]:
    """Route every Bedrock call made with boto3 through `recorder`.

    Raises if botocore is not installed, rather than record nothing in silence.
    """
    try:
        from botocore.client import BaseClient
        from botocore.exceptions import ClientError
    except ImportError as exc:
        raise RuntimeError("botocore is not importable — install boto3") from exc

    original = BaseClient._make_api_call
    if getattr(original, "__llmtivo_patched__", False):
        raise RuntimeError("Bedrock is already intercepted — a double patch would record twice")

    def make_api_call(client: Any, operation: str, params: dict[str, Any]) -> Any:
        service = client.meta.service_model.service_name
        if service not in _SERVICES or recorder.mode is Mode.OFF or is_nested(recorder):
            return original(client, operation, params)

        def perform() -> Any:
            try:
                return _received(original(client, operation, params))
            except ClientError as error:
                metadata = error.response.get("ResponseMetadata", {})
                kept = {k: v for k, v in metadata.items() if k in _METADATA}
                return {"error": {**error.response, "ResponseMetadata": kept}}

        recorded = recorder.call(bedrock_request(operation, params), perform, codec=AUTO)
        return _answer(client, operation, recorded)

    make_api_call.__llmtivo_patched__ = True  # type: ignore[attr-defined]
    BaseClient._make_api_call = make_api_call
    try:
        yield recorder
        recorder.finish()
    finally:
        BaseClient._make_api_call = original
