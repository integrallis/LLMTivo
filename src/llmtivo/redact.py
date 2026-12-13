"""Keeping secrets off a tape that will be committed.

Git history is permanent, so this runs on the way IN rather than being someone's review
responsibility. Three filters, because each one misses what the others catch:

  * **By key** — `api_key`, `authorization` and friends, at any depth of the REQUEST.
  * **By value** — a credential interpolated into a prompt, or echoed back in a RESPONSE, is just
    text. Every value found in a credential-looking environment variable is substituted everywhere.
  * **By shape** — a key that was never in this environment still looks like a key.

Responses are never filtered by key: an OpenAI logprob entry has a field called `token`, and
dropping it would corrupt the answer.
"""

from __future__ import annotations

import base64
import json
import os
import re
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from llmtivo.codec import FLOATS, TAG

#: Stands in for a redacted secret, so the tape still reads as a request rather than losing a field.
REDACTED = "<REDACTED>"

#: Credential fields, redacted wherever they appear in a request. Compared lowercase, `-` as `_`.
_CREDENTIAL_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "x_api_key",
        "x_goog_api_key",
        "authorization",
        "proxy_authorization",
        "auth",
        "token",
        "access_token",
        "refresh_token",
        "id_token",
        "session_token",
        "auth_token",
        "bearer_token",
        "secret",
        "client_secret",
        "secret_key",
        "access_key",
        "private_key",
        "aws_access_key_id",
        "aws_secret_access_key",
        "aws_session_token",
        "password",
        "passwd",
        "cookie",
        "set_cookie",
    }
)

#: Transport objects, dropped from the top level of a request: noise at best, credentials at worst.
_TRANSPORT_KEYS = frozenset({"headers", "extra_headers", "client", "http_client"})

#: Environment variable NAMES that hold a credential. Matched by ending, so a provider this has
#: never heard of is still covered.
_SECRET_NAME = re.compile(
    r"(?:_KEY|APIKEY|ACCESS_KEY_ID|TOKEN|SECRET|PASSWORD|PASSWD|_PAT|CREDENTIALS?)$", re.IGNORECASE
)

#: The login part of a connection URL.
_URL_LOGIN = re.compile(r"://([^/\s:@]*):([^@\s/]+)@")

#: Below this, a "secret" is too likely to be an ordinary word or number to substitute everywhere:
#: `X_TOKEN=1` would rewrite every `1` on the tape.
_MIN_LENGTH = 8

#: Well-known key formats, each specific enough not to match prose.
_KEY_SHAPES = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    r"sk-(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{20,}"  # OpenAI, Anthropic, OpenRouter, DeepSeek
    r"|AIza[A-Za-z0-9_-]{35}"  # Google
    r"|(?:gsk|hf|xai|pplx|r8|fw)[_-](?=[A-Za-z0-9]*\d)[A-Za-z0-9]{24,}"
    r"|tvly-(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{16,}"
    r"|gh[pousr]_[A-Za-z0-9]{36,}"
    r"|github_pat_[A-Za-z0-9_]{50,}"
    r"|(?:AKIA|ASIA)[A-Z0-9]{16}"
    r"|xox[abprs]-[A-Za-z0-9-]{20,}"
    r")(?![A-Za-z0-9_-])"
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    re.DOTALL,
)


def _is_file(value: str) -> bool:
    """`GOOGLE_APPLICATION_CREDENTIALS` names a file; the path is not the credential."""
    try:
        return Path(value).is_file()
    except (OSError, ValueError):
        return False


def env_secrets(environ: Mapping[str, str] | None = None) -> list[str]:
    """The credential values present in this environment.

    Needs no configuration to be right on the first run — the run that records the tape you commit.
    """
    found: list[str] = []
    for name, value in (os.environ if environ is None else environ).items():
        if len(value) < _MIN_LENGTH:
            continue
        if _SECRET_NAME.search(name) and not _is_file(value):
            found.append(value)
        for user, password in _URL_LOGIN.findall(value):
            found.append(value)
            # `postgres:postgres@localhost` is a default, not a secret, and redacting the bare word
            # would rewrite every prompt that mentions the database
            if len(password) >= _MIN_LENGTH and password not in (user, "password", "postgres"):
                found += [password, unquote(password)]
    return found


class Redactor:
    """Substitutes secrets in anything about to be written."""

    def __init__(
        self, secrets: Iterable[str | None] = (), hook: Callable[[str], str] | None = None
    ) -> None:
        # empty entries are dropped: an unset variable read as "" would otherwise match between
        # every character of every request and redact the whole tape
        values = {s for s in secrets if s}
        # a secret quoted inside a JSON string (tool-call arguments) appears in its escaped form
        values |= {json.dumps(s)[1:-1] for s in values}
        # and fingerprints are made of text whose whitespace has been collapsed
        values |= {" ".join(s.split()) for s in values}
        # longest first, so a secret that contains another is not left half-redacted
        alternatives = "|".join(re.escape(s) for s in sorted(values, key=len, reverse=True))
        self._known = re.compile(alternatives) if alternatives else None
        self._hook = hook

    def _spans(self, text: str) -> list[tuple[int, int]]:
        spans = [m.span() for m in _KEY_SHAPES.finditer(text)]
        if self._known:
            spans += [m.span() for m in self._known.finditer(text)]
        merged: list[tuple[int, int]] = []
        for start, end in sorted(spans):
            if merged and start < merged[-1][1]:
                merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
            else:
                merged.append((start, end))
        return merged

    def text(self, text: str) -> str:
        """`text` without its secrets, then whatever the caller's own hook does."""
        for start, end in reversed(self._spans(text)):
            text = text[:start] + REDACTED + text[end:]
        return self._hook(text) if self._hook else text

    def value(self, value: Any) -> Any:
        """Redact every string in a JSON-shaped value, at any depth."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, dict) and value.get(TAG) == FLOATS:
            return value  # numbers, whatever their encoding happens to spell
        if isinstance(value, dict) and _is_bytes(value):
            return _as_base64({**value, "base64": self._binary(_as_text(value)["base64"])})
        if isinstance(value, dict):
            return {
                (self.text(k) if isinstance(k, str) else k): self.value(v) for k, v in value.items()
            }
        if isinstance(value, (list, tuple)):
            return [self.value(v) for v in value]
        return value

    def _binary(self, text: str) -> str:
        """Redact bytes read as text. The hook only sees them if they ARE text."""
        for start, end in reversed(self._spans(text)):
            text = text[:start] + REDACTED + text[end:]
        return self._hook(text) if self._hook and not _SURROGATE.search(text) else text

    def drops(self, key: Any) -> bool:
        """Whether a request's field is left out altogether."""
        return _name(key) in _CREDENTIAL_KEYS or _name(key) in _TRANSPORT_KEYS

    def nested(self, value: Any) -> Any:
        """Redact something inside a request, by key as well as by value."""
        return self.value(_mask_credentials(value))

    def chunks(self, chunks: list[Any]) -> list[Any]:
        """Redact a stream, including a secret SPLIT across chunks.

        A model streams a key back a few characters at a time, so no single chunk contains it.
        Chunks of one stream share a shape: the strings at the same place in consecutive chunks are
        joined, searched as one text, and the matching pieces are cut where they lie.

        Twice, because "the same place" has two meanings: by position, and by the `index` that says
        which of several interleaved answers (`n=2`) a piece belongs to.
        """
        chunks = [_map_bytes(c, _as_text) for c in chunks]  # also a copy, safe to edit in place
        for by_index in (False, True):
            places: dict[tuple[Any, ...], list[tuple[dict[Any, Any] | list[Any], Any]]] = {}
            for index in range(len(chunks)):
                _collect(chunks, index, (), places, by_index=by_index)
            for owners in places.values():
                pieces = [owner[key] for owner, key in owners]
                spans = self._spans("".join(pieces))
                if spans:
                    for (owner, key), piece in zip(owners, _cut(pieces, spans), strict=True):
                        owner[key] = piece
        redacted: list[Any] = self.value([_map_bytes(c, _as_base64) for c in chunks])
        return redacted


#: What `surrogateescape` turns a byte into when it is not text.
_SURROGATE = re.compile("[\udc80-\udcff]")


def _is_bytes(value: dict[Any, Any]) -> bool:
    """Whether this is how [llmtivo.codec] writes bytes, which would otherwise hide what they say."""
    return value.get(TAG) in ("bytes", "bytearray") and isinstance(value.get("base64"), str)


def _as_text(value: dict[Any, Any]) -> dict[Any, Any]:
    raw = base64.b64decode(value["base64"])
    return {**value, "base64": raw.decode("utf-8", "surrogateescape")}


def _as_base64(value: dict[Any, Any]) -> dict[Any, Any]:
    raw = value["base64"].encode("utf-8", "surrogateescape")
    return {**value, "base64": base64.b64encode(raw).decode("ascii")}


def _map_bytes(value: Any, change: Callable[[dict[Any, Any]], dict[Any, Any]]) -> Any:
    """A copy of a JSON-shaped value with `change` applied to every encoded byte string in it."""
    if isinstance(value, dict):
        if _is_bytes(value):
            return change(value)
        return {k: _map_bytes(v, change) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_map_bytes(v, change) for v in value]
    return value


def is_credential(name: Any) -> bool:
    """Whether a field or parameter of this name holds a credential."""
    return _name(name) in _CREDENTIAL_KEYS


def _name(key: Any) -> str:
    return str(key).lower().replace("-", "_")


def _mask_credentials(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: REDACTED
            if _name(k) in _CREDENTIAL_KEYS and isinstance(v, str) and v
            else _mask_credentials(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_mask_credentials(v) for v in value]
    return value


def _collect(
    owner: Any,
    key: Any,
    path: tuple[Any, ...],
    places: dict[tuple[Any, ...], list[tuple[dict[Any, Any] | list[Any], Any]]],
    *,
    by_index: bool,
) -> None:
    """File every string under `owner[key]` by its path WITHIN its chunk."""
    value = owner[key]
    if by_index and isinstance(value, dict) and type(value.get("index")) is int:
        # its own index says which answer it belongs to; where it sits in a list does not
        path = (*(path[:-1] if isinstance(owner, list) else path), "index", value["index"])
    if isinstance(value, str):
        places.setdefault(path, []).append((owner, key))
    elif isinstance(value, dict):
        for k in value:
            _collect(value, k, (*path, k), places, by_index=by_index)
    elif isinstance(value, list):
        for i in range(len(value)):
            _collect(value, i, (*path, i), places, by_index=by_index)


def _cut(pieces: list[str], spans: list[tuple[int, int]]) -> list[str]:
    """`pieces` with each span replaced: the marker where it starts, nothing where it continues."""
    out: list[str] = []
    offset = 0
    for piece in pieces:
        kept, cursor = "", 0
        for start, end in spans:
            lo, hi = max(start - offset, 0), min(end - offset, len(piece))
            if lo < hi:
                kept += piece[cursor:lo] + (REDACTED if start >= offset else "")
                cursor = hi
        out.append(kept + piece[cursor:])
        offset += len(piece)
    return out
