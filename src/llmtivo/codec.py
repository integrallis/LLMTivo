"""How a response becomes JSON, and comes back as the SAME TYPE it was.

A cassette is JSON. `json.dumps(default=str)` turns an unknown object into its `repr`, so a replayed
`AIMessage` arrives as a STRING and the application's next line — `response.content` — raises. Worse,
it raises only on replay, long after the recording that caused it was committed.

So [AUTO][llmtivo.codec.AUTO] rebuilds every type it knows, and REFUSES one it does not while the
recording is still being made. Plain JSON is stored untouched; anything else is a tagged object
naming what to rebuild.
"""

from __future__ import annotations

import base64
import dataclasses
import datetime
import decimal
import enum
import importlib
import sys
import uuid
from array import array
from collections.abc import Callable
from typing import Any

#: Marks a tagged value. The tag's value is the kind, or `module:qualname` for an object.
TAG = "__llmtivo__"

#: Marks which LangChain message class a payload came from. A chunk replayed as a whole message
#: breaks `+` concatenation in streaming consumers.
_MESSAGE_TAG = "__lc_class__"

#: LangGraph's `Command` — what a STATE-MUTATING tool returns instead of a value.
_COMMAND_TAG = "__lg_command__"


#: The kind of a list of floats stored as binary float32.
FLOATS = "f32"

#: Fewer floats than this are as short as text, and easier to read.
_FEW = 16


class UnrecordableResponse(TypeError):
    """A response holds something that cannot be rebuilt from a tape.

    Raised while RECORDING. Storing a lossy stand-in would move the failure to some later replay,
    far from its cause."""


class Codec:
    """A pair of functions translating a response to and from JSON."""

    def __init__(
        self,
        encode: Callable[[Any], Any] = lambda v: v,
        decode: Callable[[Any], Any] = lambda v: v,
    ) -> None:
        self.encode = encode
        self.decode = decode


#: The no-op codec, for a client whose responses are already JSON-safe.
IDENTITY = Codec()

#: Types whose text form rebuilds them exactly.
_TEXTUAL: dict[str, tuple[type, Callable[[Any], str], Callable[[str], Any]]] = {
    "datetime": (datetime.datetime, lambda v: v.isoformat(), datetime.datetime.fromisoformat),
    "date": (datetime.date, lambda v: v.isoformat(), datetime.date.fromisoformat),
    "time": (datetime.time, lambda v: v.isoformat(), datetime.time.fromisoformat),
    "decimal": (decimal.Decimal, str, decimal.Decimal),
    "uuid": (uuid.UUID, str, uuid.UUID),
}


def path_of(cls: type) -> str:
    """`module:qualname`, the address a class is rebuilt from."""
    return f"{cls.__module__}:{cls.__qualname__}"


def resolve(path: str) -> Any:
    """The object at `module:qualname`, or None when it cannot be found."""
    module_name, _, qualname = path.partition(":")
    try:
        found: Any = sys.modules.get(module_name) or importlib.import_module(module_name)
        for part in qualname.split("."):
            found = getattr(found, part)
    except (ImportError, AttributeError, ValueError):
        return None
    return found


def _address(value: Any) -> str:
    """Where to find `value`'s class again, checked NOW rather than on some later replay."""
    cls = type(value)
    # `ParsedChatCompletion[Foo]` is made on the fly; the class it was made from is importable
    cls = getattr(cls, "__pydantic_generic_metadata__", {}).get("origin") or cls
    path = path_of(cls)
    if resolve(path) is not cls:
        raise UnrecordableResponse(f"a {path} cannot be rebuilt: the class is not importable")
    return path


#: Message fields that can hold ANYTHING, so their contents keep their types rather than going
#: through pydantic's `json` mode. `langchain-litellm` puts LiteLLM's own `Usage` in the metadata.
_FREE_FORM = ("artifact", "additional_kwargs", "response_metadata")


def _is_message(value: Any) -> bool:
    module = sys.modules.get("langchain_core.messages")
    return (
        module is not None
        and isinstance(value, module.BaseMessage)
        and getattr(module, type(value).__name__, None) is type(value)
    )


def _is_pydantic(value: Any) -> bool:
    module = sys.modules.get("pydantic")
    return module is not None and isinstance(value, module.BaseModel)


def encode(value: Any) -> Any:
    """`value` as JSON, tagged wherever JSON alone would lose its type."""
    if value is None or type(value) in (str, int, float, bool):
        return value
    if type(value) is list:
        return _encode_floats(value) or [encode(v) for v in value]
    if type(value) is dict:
        return _encode_dict(value)
    for encoder in (_encode_builtin, _encode_framework, _encode_object):
        encoded = encoder(value)
        if encoded is not None:
            return encoded
    raise UnrecordableResponse(f"a {path_of(type(value))} cannot be rebuilt from a tape")


def _encode_floats(value: list[Any]) -> dict[str, Any] | None:
    """An embedding in under half the space — when float32 holds every number in it EXACTLY.

    Hosted models compute in float32, so it nearly always does. A local model may not."""
    if len(value) < _FEW or not all(type(v) is float for v in value):
        return None
    packed = array("f", value)
    if packed.tolist() != value:  # also when there is a NaN, which equals nothing
        return None
    return {TAG: FLOATS, "base64": base64.b64encode(_little(packed).tobytes()).decode("ascii")}


def _little(floats: array[float]) -> array[float]:
    """The same bytes on every machine."""
    if sys.byteorder == "big":  # pragma: no cover - no such machine in CI
        floats.byteswap()
    return floats


def _encode_dict(value: dict[Any, Any]) -> dict[str, Any]:
    plain = all(type(k) is str for k in value)
    if plain and not any(k in value for k in (TAG, _MESSAGE_TAG, _COMMAND_TAG)):
        return {k: encode(v) for k, v in value.items()}
    return {TAG: "dict", "items": [[encode(k), encode(v)] for k, v in value.items()]}


def _encode_builtin(value: Any) -> Any:
    kind = type(value)
    if kind in (tuple, set, frozenset):
        return {TAG: kind.__name__, "items": [encode(v) for v in value]}
    if kind in (bytes, bytearray):
        return {TAG: kind.__name__, "base64": base64.b64encode(value).decode("ascii")}
    for name, (cls, to_text, _) in _TEXTUAL.items():
        if kind is cls:
            return {TAG: name, "text": to_text(value)}
    if isinstance(value, enum.Enum):
        return {TAG: _address(value), "enum": value.name}
    if kind.__module__ == "numpy" and hasattr(value, "tolist") and hasattr(value, "dtype"):
        return {TAG: "numpy", "dtype": str(value.dtype), "data": encode(value.tolist())}
    if isinstance(value, Exception):  # handed back rather than raised: `return_exceptions=True`
        return {
            TAG: "exception",
            "error": importlib.import_module("llmtivo.errors").encode_error(value),
        }
    return None


def _encode_framework(value: Any) -> Any:
    if _is_message(value):
        payload: dict[str, Any] = value.model_dump(mode="json", exclude=set(_FREE_FORM))
        for name in _FREE_FORM:
            if (held := getattr(value, name, None)) is not None:
                payload[name] = encode(held)
        payload[_MESSAGE_TAG] = type(value).__name__
        return payload
    if type(value).__module__ == "langgraph.types":
        if type(value).__name__ == "Command":
            fields = {k: encode(getattr(value, k)) for k in ("update", "goto", "graph", "resume")}
            return {_COMMAND_TAG: True, **fields}
        if type(value).__name__ == "Send":
            return {TAG: "send", "node": value.node, "arg": encode(value.arg)}
    return None


def _encode_object(value: Any) -> Any:
    """A pydantic model or dataclass, field by field so nested objects keep their own types."""
    if _is_pydantic(value):
        return _encode_pydantic(value)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {f.name: encode(getattr(value, f.name)) for f in dataclasses.fields(value)}
        return {TAG: _address(value), "fields": fields}
    return None


def _encode_pydantic(value: Any) -> dict[str, Any]:
    declared = type(value).model_fields
    held = {k: getattr(value, k) for k in declared if hasattr(value, k)}
    fields = {k: encode(v) for k, v in {**held, **(value.__pydantic_extra__ or {})}.items()}
    encoded = {TAG: _address(value), "fields": fields, "set": sorted(value.model_fields_set)}
    # LiteLLM DELETES what a provider left out. Said outright, so that a field its next version
    # adds is not mistaken for one of these
    absent = [k for k in declared if k not in held]
    return {**encoded, "absent": absent} if absent else encoded


def decode(value: Any) -> Any:
    """The inverse of [encode][llmtivo.codec.encode]."""
    if isinstance(value, list):
        return [decode(v) for v in value]
    if not isinstance(value, dict):
        return value
    if _MESSAGE_TAG in value:
        return _decode_message(value)
    if value.get(_COMMAND_TAG):
        return _decode_command(value)
    if TAG in value:
        return _decode_tagged(value)
    return {k: decode(v) for k, v in value.items()}


def _decode_message(payload: dict[str, Any]) -> Any:
    """An unrecognised class comes back as the raw dict rather than guessed at: handing back the
    wrong message type would fail later, somewhere unrelated to the cause."""
    messages = importlib.import_module("langchain_core.messages")
    fields = {k: v for k, v in payload.items() if k != _MESSAGE_TAG}
    fields.update({name: decode(fields[name]) for name in _FREE_FORM if name in fields})
    cls = getattr(messages, payload[_MESSAGE_TAG], None)
    return cls(**fields) if cls is not None else fields


def _decode_command(payload: dict[str, Any]) -> Any:
    command = importlib.import_module("langgraph.types").Command
    return command(
        update=decode(payload.get("update")),
        goto=decode(payload.get("goto")) or (),
        graph=payload.get("graph"),
        resume=decode(payload.get("resume")),
    )


_CONTAINERS: dict[str, Callable[[Any], Any]] = {
    "dict": dict,
    "tuple": tuple,
    "set": set,
    "frozenset": frozenset,
}


def _decode_tagged(payload: dict[str, Any]) -> Any:
    kind = payload[TAG]
    if kind in _CONTAINERS:
        return _CONTAINERS[kind](decode(v) for v in payload["items"])
    if kind in ("bytes", "bytearray"):
        raw = base64.b64decode(payload["base64"])
        return raw if kind == "bytes" else bytearray(raw)
    if kind == FLOATS:
        return _little(array("f", base64.b64decode(payload["base64"]))).tolist()
    if kind in _TEXTUAL:
        return _TEXTUAL[kind][2](payload["text"])
    if kind == "numpy":
        numpy = importlib.import_module("numpy")
        return numpy.array(decode(payload["data"]), dtype=payload["dtype"])[()]
    if kind == "exception":
        return importlib.import_module("llmtivo.errors").decode_error(payload["error"])
    if kind == "send":
        return importlib.import_module("langgraph.types").Send(
            payload["node"], decode(payload["arg"])
        )
    return _decode_object(payload)


def _decode_object(payload: dict[str, Any]) -> Any:
    cls = resolve(payload[TAG])
    if cls is None:
        raise UnrecordableResponse(
            f"the tape holds a {payload[TAG]}, which no longer exists — re-record this test"
        )
    if "enum" in payload:
        return cls[payload["enum"]]
    fields = {k: decode(v) for k, v in payload["fields"].items()}
    if dataclasses.is_dataclass(cls) and isinstance(cls, type):
        rebuilt: Any = object.__new__(cls)  # not __init__: it may validate, derive or refuse fields
        for name, value in fields.items():
            object.__setattr__(rebuilt, name, value)
        return rebuilt
    # `model_construct` rather than validation: these are the values the model HELD, and providers
    # do return things their own SDK's types would reject. Called on the base class because some
    # SDKs override it.
    construct = importlib.import_module("pydantic").BaseModel.model_construct.__func__
    model = construct(cls, set(payload["set"]), **fields)
    for name in payload.get("absent", ()):
        vars(model).pop(name, None)
    return model


#: Rebuilds LangChain messages, LangGraph commands, pydantic models, dataclasses and the standard
#: types JSON lacks. The default everywhere.
AUTO = Codec(encode, decode)
