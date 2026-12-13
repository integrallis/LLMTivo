"""Request fingerprinting — the drift detector behind ordinal keying.

A fingerprint is a short, stable digest of what was ASKED. It is never the cassette key (see
[llmtivo.cassette] for why order beats content-hashing); it is the evidence that the recording still
belongs to the call being replayed.

EVERYTHING in the request counts, except what is listed as not being part of the question:

  * sampling and transport — temperature, max_tokens, timeouts, keys, request ids. A test that
    retunes temperature has not changed the question it asked.
  * tool SCHEMAS, which churn. The names of the tools offered do count.
  * identifiers that are new on every run, such as message and tool-call ids.

That default used to be the other way round: only `messages` and tool names were read, so a changed
`system` prompt, Gemini's `contents` or a new `response_format` replayed the old answer in silence.
An unknown field now causes a drift somebody sees, not a wrong answer nobody does.

## Versions

Each interaction records which algorithm digested it. A tape made by an older llmtivo is compared
with the OLD algorithm, so improving this module never tells anyone their prompt changed.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import re
from collections.abc import Callable, Iterable
from typing import Any

from llmtivo.keys_v1 import (
    compact,
    digest_of,
    fingerprint_v1,
    messages_v1,
    normalize,
    stable,
)
from llmtivo.memo import Memo
from llmtivo.normalizers import Normalizer, Normalizers

__all__ = [
    "VERSION",
    "DescribedRequest",
    "Fingerprinter",
    "fingerprint",
    "fingerprint_v1",
    "is_runnable_config",
]

#: The algorithm [fingerprint][llmtivo.keys.fingerprint] implements. 1 is everything before 0.2.
VERSION = 2

#: Request fields that are not part of the question.
NOT_ASKED = frozenset(
    {
        # sampling
        "temperature",
        "top_p",
        "top_k",
        "max_tokens",
        "max_completion_tokens",
        "max_output_tokens",
        "maxOutputTokens",
        "topP",
        "topK",
        "seed",
        "frequency_penalty",
        "presence_penalty",
        "logit_bias",
        "logprobs",
        "top_logprobs",
        "n",
        "stop",
        "stop_sequences",
        "stopSequences",
        "maxTokens",
        "inferenceConfig",
        "num_predict",
        "num_ctx",
        "keep_alive",
        # transport
        "stream_options",
        "timeout",
        "request_timeout",
        "http_options",
        "max_retries",
        "num_retries",
        "service_tier",
        "parallel_tool_calls",
        "user",
        "safety_identifier",
        "prompt_cache_key",
        "prompt_cache_retention",
        "metadata",
        "store",
        "headers",
        "extra_headers",
        "extra_query",
        "api_key",
        "api_base",
        "base_url",
        "api_version",
        "client",
        "http_client",
        "run_id",
        "request_id",
        # observers
        "callbacks",
        "run_manager",
        "logger_fn",
        # how a test asks LiteLLM for a canned answer
        "mock_response",
    }
)

#: Fields with a digest of their own, below.
_HANDLED = frozenset({"model", "messages", "tools", "texts", "embedding", "tool", "args", "kwargs"})

#: Message fields that differ between two identical runs, or only describe delivery.
_MESSAGE_NOISE = frozenset(
    {"role", "content", "id", "call_id", "tool_call_id", "status", "cache_control"}
    | {"annotations", "provider_specific_fields"}
)

#: What a LangChain `RunnableConfig` may hold: how to run the call, never what it asks.
_RUNNABLE_CONFIG = frozenset(
    {"tags", "metadata", "callbacks", "run_name", "max_concurrency", "recursion_limit"}
    | {"configurable", "run_id"}
)

#: The memory address in a default `repr`, different in every process.
_ADDRESS = re.compile(r" at 0x[0-9a-fA-F]+")


class DescribedRequest(dict[str, Any]):
    """A request that also knows how an older llmtivo would have described it, so that old tapes
    are still recognised."""

    legacy: dict[str, Any]


def is_runnable_config(value: Any) -> bool:
    """Whether `value` is a LangChain `RunnableConfig`, which says how to run a call."""
    return isinstance(value, dict) and bool(value) and _RUNNABLE_CONFIG.issuperset(value)


def _dumped(value: Any) -> Any:
    """An SDK object as its fields; anything else, a CLASS of SDK object included, as it is."""
    dump = None if isinstance(value, (dict, type)) else getattr(value, "model_dump", None)
    return dump(exclude_none=True) if callable(dump) else value


def _describe(value: Any) -> Any:
    """A stable view of anything that is not JSON already."""
    if isinstance(value, (bytes, bytearray)):
        return f"sha256:{hashlib.sha256(value).hexdigest()}"
    if isinstance(value, enum.Enum):
        return _meaning(value.value)
    if isinstance(value, type):
        # a structured-output schema
        to_schema: Callable[[], Any] | None = getattr(value, "model_json_schema", None)
        return [value.__qualname__, _meaning(to_schema())] if to_schema else value.__qualname__
    if (fields := _dumped(value)) is not value:
        return _meaning(fields)
    if dataclasses.is_dataclass(value):
        return {f.name: _meaning(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if callable(value) and hasattr(value, "__qualname__"):
        return value.__qualname__
    return _ADDRESS.sub("", str(value))


def _meaning(value: Any) -> Any:
    """A JSON-safe view of `value` in which only a change of meaning is a change.

    Nothing nested is dropped: in a schema, `"additionalProperties": false` is not the same as
    saying nothing."""
    if isinstance(value, str):
        return normalize(value)
    if value is None or isinstance(value, (int, float)):
        return value
    if isinstance(value, dict):
        return {str(k): _meaning(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_meaning(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_meaning(v) for v in value), key=repr)
    return _describe(value)


def _absent(value: Any) -> bool:
    """`tools=[]` and leaving the argument out ask the same thing. `think=False` does not."""
    return value is None or (isinstance(value, (str, list, dict)) and not value)


def _fields_of(message: Any) -> dict[str, Any]:
    """A message object's fields beyond role and content."""
    if hasattr(message, "response_metadata"):  # LangChain: the rest is bookkeeping
        return {"tool_calls": getattr(message, "tool_calls", None)}
    fields = _dumped(message)
    return fields if isinstance(fields, dict) else {}


def _tool_calls(calls: Any) -> Any:
    """What was called and with what. The call's own id is new every time."""
    if not isinstance(calls, (list, tuple)):
        return _meaning(calls)
    out = []
    for call in calls:
        fields = _dumped(call)
        if isinstance(fields, dict):
            fields = {k: v for k, v in fields.items() if k not in ("id", "index", "type")}
        out.append(_meaning(fields))
    return out


def _message(message: Any, basic: dict[str, str]) -> dict[str, Any]:
    """`basic` (role and content, as ever) plus whatever else the message says."""
    fields = message if isinstance(message, dict) else _fields_of(message)
    more = {
        k: _tool_calls(v) if k == "tool_calls" else _meaning(v)
        for k, v in fields.items()
        if k not in _MESSAGE_NOISE and not _absent(v) and (k, v) != ("type", "message")
    }
    return {**basic, "more": more} if more else dict(basic)


def _listed(request: dict[str, Any]) -> list[Any]:
    """The messages, however the caller passed them."""
    raw = request.get("messages") or request.get("input") or []
    convert: Any = getattr(raw, "to_messages", None)
    if callable(convert):  # a LangChain PromptValue
        raw = convert()
    if isinstance(raw, str):
        return [{"role": "user", "content": raw}]
    return list(raw) if isinstance(raw, (list, tuple)) else [raw]


def _said(message: Any) -> dict[str, Any]:
    return _message(message, messages_v1({"messages": [message]})[0])


def _read(tool: Any, *names: str) -> Any:
    """The first of `names` that `tool` has, as a key or as an attribute."""
    if isinstance(tool, dict):
        return next((tool[name] for name in names if tool.get(name)), None)
    return next((found for name in names if (found := getattr(tool, name, None))), None)


def _tool_name(tool: Any) -> Any:
    if not isinstance(tool, dict):
        return _read(tool, "name", "__name__")
    function = tool.get("function")
    # a hosted tool such as `{"type": "web_search"}` is named by its type
    return _read(function if isinstance(function, dict) else tool, "name") or tool.get("type")


def _tool_names(tools: Any) -> list[str]:
    """The names offered, however the provider nests them."""
    if not isinstance(tools, (list, tuple)):
        tools = [tools] if tools else []
    names: list[str] = []
    for tool in tools:
        if declared := _read(tool, "function_declarations", "functionDeclarations"):  # Gemini
            names += _tool_names(list(declared))
        elif name := _tool_name(tool):
            names.append(str(name))
    return sorted(names)


def _is_question(key: str, value: Any, request: dict[str, Any]) -> bool:
    """Whether a field says something about what was asked that nothing else has covered."""
    if key in _HANDLED or key in NOT_ASKED or _absent(value) or is_runnable_config(value):
        return False
    if key == "stream":
        return value is not False  # every API's default
    # without `messages`, the input was digested as the messages
    return key != "input" or bool(request.get("messages"))


def _options(value: Any) -> Any:
    """A field's value. Gemini keeps its sampling, and its tools, INSIDE `config`."""
    value = _dumped(value)
    if not isinstance(value, dict):
        return value
    return {
        k: _tool_names(v) if k == "tools" else v
        for k, v in value.items()
        if k not in NOT_ASKED and not _absent(v)
    }


class Fingerprinter:
    """Digests requests, rendering each distinct message only once.

    `scrub` redacts what is digested. A secret that a tool returned is already redacted when replay
    quotes it in the next prompt, so recording has to digest that prompt the way it will look."""

    def __init__(
        self, scrub: Callable[[Any], Any] | None = None, normalizers: Iterable[Normalizer] = ()
    ) -> None:
        self._scrub = scrub
        self._normalizers = Normalizers(normalizers)
        self._message = Memo(lambda message: self._json(_said(message)))
        self._item = Memo(lambda item: self._json(_meaning(item)))

    def view(self, value: Any) -> Any:
        """A JSON-shaped value as this digests it: redacted, then normalized."""
        return self._normalizers.value(self._scrub(value) if self._scrub else value)

    def _json(self, value: Any) -> bytes:
        return compact(self.view(value))

    def _fields(self, fields: dict[str, bytes]) -> bytes:
        named = sorted((self.view(name), value) for name, value in fields.items())
        return b"{" + b",".join(compact(name) + b":" + value for name, value in named) + b"}"

    def _extra(self, value: Any) -> bytes:
        if isinstance(value, (list, tuple)):  # Gemini's `contents` is a history as well
            return _array(self._item(item) for item in value)
        return self._json(_meaning(value))

    def __call__(self, request: dict[str, Any]) -> str:
        """A stable digest of the request's MEANING (see the module docstring for what counts)."""
        request = self._normalizers.request(request)
        material = {
            "model": self._json(str(request.get("model", ""))),
            "messages": _array(self._message(message) for message in _listed(request)),
            "tools": self._json(_tool_names(request.get("tools"))),
        }
        # added only when present, so a plain chat call digests exactly as it always has
        if "texts" in request:  # an embedding: the texts ARE the question
            material["texts"] = self._json(stable(request.get("texts")))
        if "tool" in request:
            material["tool"] = self._json(str(request.get("tool", "")))
            material["args"] = self._json(stable(request.get("args")))
            material["kwargs"] = self._json(stable(request.get("kwargs")))
        asked = {k: _options(v) for k, v in request.items() if _is_question(k, v, request)}
        if extras := {k: self._extra(v) for k, v in asked.items() if v != {}}:
            material["extras"] = self._fields(extras)
        return digest_of(self._fields(material))


def _array(items: Iterable[bytes]) -> bytes:
    return b"[" + b",".join(items) + b"]"


def fingerprint(request: dict[str, Any], scrub: Callable[[Any], Any] | None = None) -> str:
    """The digest of one request on its own. See [Fingerprinter][llmtivo.keys.Fingerprinter]."""
    return Fingerprinter(scrub)(request)
