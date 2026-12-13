"""HTTP, as far as a recorded model call needs it: which requests ask a model something, and what
the replies look like on a tape.

Nothing here sends or intercepts anything. See [llmtivo.http] for that.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Iterable
from typing import Any
from urllib.parse import parse_qsl

from llmtivo.redact import is_credential

#: The calls that ask a model something: how the path ends, and the fields the JSON body must have.
#:
#: Both, because neither is enough. `/v1/messages` could be anybody's; with a `model` and a list of
#: `messages` in it, it is Anthropic's. And neither says WHERE, so a model server on any host or
#: behind any proxy is covered, and nothing has to be kept up to date when a provider appears.
_CALLS: list[tuple[re.Pattern[str], frozenset[str]]] = [
    (re.compile(rf"(?:{path})$"), frozenset(fields.split()))
    for path, fields in (
        (r"/chat/completions", "messages"),
        (r"/(?:completions|fim/completions)", "prompt"),
        (r"/responses", "input"),
        (r"/responses", "prompt"),  # a stored prompt
        (r"/messages(?:/count_tokens)?", "model messages"),
        (r"/embeddings", "input"),
        (r"/moderations", "input"),
        (r"/(?:re)?rank", "query documents"),
        (r"/rerank", "query texts"),  # Hugging Face's inference server
        (r"/v\d+/chat", "model messages"),  # Cohere
        (r"/v\d+/embed", "model"),
        (r":(?:stream)?[gG]enerateContent|:countTokens", "contents"),  # Gemini, and on Vertex
        (r":embedContent", "content"),
        (r":batchEmbedContents", "requests"),
        (r":(?:streamR|r)awPredict", "messages"),  # Claude and Mistral on Vertex
        (r"/api/chat", "model messages"),  # Ollama
        (r"/api/(?:generate|embeddings)", "model prompt"),
        (r"/api/embed", "model input"),
        (r"/model/[^/]+/invoke(?:-with-response-stream)?", ""),  # Claude's own Bedrock client
    )
]

#: Where the model is named when the body does not say.
_MODEL_IN_PATH = re.compile(r"/(?:models|deployments|model)/([^/:]+)")

#: Response headers worth keeping. The rest are new every time, or say whose account it was.
_KEPT_HEADERS = re.compile(
    r"content-type|retry-after(?:-ms)?|x-should-retry|(?:x-)?request-id"
    r"|(?:x|anthropic)-ratelimit-.*",
    re.IGNORECASE,
)

#: No longer true once a body has been decoded.
_ENCODING_HEADERS = frozenset({"content-encoding", "content-length", "transfer-encoding"})

#: The content types that arrive a piece at a time.
_STREAMED = ("text/event-stream", "application/x-ndjson", "application/vnd.amazon.eventstream")

_EVENT_END = re.compile(rb"\r\n\r\n|\n\n|\r\r")
_LINE_END = re.compile(rb"\n")


# ---- requests ----------------------------------------------------------------------------


def _is_named(url: Any, hosts: Iterable[str]) -> bool:
    """Whether `url` is on one of `hosts`, each a name with or without a port."""
    port = url.port or {"http": 80, "https": 443}.get(url.scheme)
    return not {url.host, f"{url.host}:{port}"}.isdisjoint(hosts)


def _body_of(request: Any) -> Any:
    """The request's JSON, or a digest of anything else."""
    content: bytes = request.content
    if not content:
        return {}
    try:
        return json.loads(content)
    except ValueError:
        # an upload is delimited by a string that is random every time
        _, _, boundary = request.headers.get("content-type", "").partition("boundary=")
        content = content.replace(boundary.strip('"').encode(), b"")
        return {"body": f"sha256:{hashlib.sha256(content).hexdigest()}"}


def may_ask(request: Any, hosts: Iterable[str] = ()) -> bool:
    """Whether a request is worth reading to see if it asks a model something."""
    path = request.url.path
    return _is_named(request.url, hosts) or (
        request.method == "POST" and any(pattern.search(path) for pattern, _ in _CALLS)
    )


def describe(request: Any, hosts: Iterable[str] = ()) -> dict[str, Any] | None:
    """What an HTTP request asks, in the shape every other seam uses. None when it is not for us.

    The host is stored but is not part of the question, and the query string, where Gemini accepts
    an API key, only ever as the named parameters that are not credentials."""
    url, path = request.url, request.url.path
    body = _body_of(request)
    fields = body if isinstance(body, dict) else {"body": body}
    known = any(p.search(path) and needs.issubset(fields) for p, needs in _CALLS)
    if not known and not _is_named(url, hosts):
        return None
    in_path = _MODEL_IN_PATH.search(path)
    described = {
        "model": str(fields.get("model") or (in_path.group(1) if in_path else "")),
        "endpoint": re.split(r"[/:]", path)[-1] if known else f"{request.method} {path}",
        "api_base": f"{url.scheme}://{url.netloc.decode('ascii')}",
        **{k: v for k, v in fields.items() if k != "model"},
    }
    if not known:
        asked = parse_qsl(url.query.decode("ascii"))
        described["url_query"] = {k: v for k, v in asked if not is_credential(k) and k != "key"}
    return described


# ---- replies -----------------------------------------------------------------------------


def is_streamed(response: Any) -> bool:
    """Whether this reply arrives a piece at a time. What the CLIENT asked for does not say:
    Anthropic's reads every reply as a stream."""
    return str(response.headers.get("content-type", "")).lower().startswith(_STREAMED)


def head_of(response: Any) -> dict[str, Any]:
    """The status and the headers worth keeping."""
    kept = [[k, v] for k, v in response.headers.items() if _KEPT_HEADERS.fullmatch(k)]
    return {"status": response.status_code, "headers": kept}


def decoded_headers(response: Any) -> list[tuple[str, str]]:
    """All of a live reply's headers that still hold once its body has been decoded."""
    return [(k, v) for k, v in response.headers.items() if k.lower() not in _ENCODING_HEADERS]


def _parsed(text: str) -> Any:
    """`text` as JSON when it is an object or a list, so that what it says can be redacted."""
    try:
        value = json.loads(text)
    except ValueError:
        return text
    return value if isinstance(value, (dict, list)) else text


def _unparsed(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def read_body(content: bytes) -> dict[str, Any]:
    """A whole body, as JSON if that is what it is."""
    try:
        return {"body": _parsed(content.decode("utf-8"))}
    except UnicodeDecodeError:
        return {"body": content}


def write_body(body: Any) -> bytes:
    """The inverse of [read_body][llmtivo.wire.read_body]."""
    return body if isinstance(body, bytes) else _unparsed(body).encode("utf-8")


class Splitter:
    """Cuts a byte stream into the events or lines it is made of, wherever the network cut it."""

    def __init__(self, response: Any) -> None:
        kind = str(response.headers.get("content-type", "")).lower()
        self._end = {
            _STREAMED[0]: _EVENT_END,
            _STREAMED[1]: _LINE_END,
        }.get(next((s for s in _STREAMED if kind.startswith(s)), ""))
        self._rest = b""

    def feed(self, data: bytes) -> list[Any]:
        """Every piece that `data` completes."""
        if self._end is None:
            return [data]
        self._rest += data
        *done, (_, tail) = self._cuts()
        self._rest = tail
        return [self._piece(piece) for _, piece in done if piece.strip()]

    def _cuts(self) -> list[tuple[int, bytes]]:
        cuts, at = [], 0
        for match in self._end.finditer(self._rest) if self._end else ():
            cuts.append((at, self._rest[at : match.start()]))
            at = match.end()
        return [*cuts, (at, self._rest[at:])]

    def finish(self) -> list[Any]:
        """What was left when the stream ended."""
        rest, self._rest = self._rest, b""
        return [self._piece(rest)] if rest.strip() else []

    def _piece(self, raw: bytes) -> Any:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw
        return {"line": _parsed(text)} if self._end is _LINE_END else {"sse": _read_event(text)}


def _read_event(text: str) -> dict[str, Any]:
    """One server-sent event. Its data is parsed: a secret the model streams is split across
    events, and can only be recognised once the text around it is gone."""
    fields: dict[str, str] = {}
    for line in text.splitlines():
        name, _, value = line.partition(":")
        value = value.removeprefix(" ")
        fields[name] = f"{fields[name]}\n{value}" if name in fields else value
    return {k: _parsed(v) if k == "data" else v for k, v in fields.items()}


def write_piece(piece: Any) -> bytes:
    """One piece of a stream, as it goes over the wire."""
    if isinstance(piece, bytes):
        return piece
    if "line" in piece:
        return f"{_unparsed(piece['line'])}\n".encode()
    event = piece["sse"]
    # `data` last: it is what an event is dispatched with
    ordered = sorted(event.items(), key=lambda field: field[0] == "data")
    lines = [f"{k}: {part}" for k, v in ordered for part in _unparsed(v).split("\n")]
    return ("\n".join(lines) + "\n\n").encode("utf-8")
