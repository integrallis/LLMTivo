"""Doing work once per distinct message, rather than once per message per turn.

An agent re-sends its whole history every turn. Digesting and redacting all of it each time makes a
run cost the square of its length, so both are remembered per message.

Never by identity: an application may edit a message in place. [freeze][llmtivo.memo.freeze] turns a
value into a key that compares by content, and Python already caches the hash of a string, so making
the key of a long message costs about as much as making the key of a short one.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Hashable
from typing import Any


class _Opaque(Exception):
    """The value holds something whose content cannot be compared."""


def _freeze(value: Any) -> Hashable:
    kind = type(value)
    if value is None or (isinstance(value, (str, bytes)) and kind in (str, bytes)):
        return value
    if kind in (int, float, bool):
        return kind.__name__, repr(value)  # 1, 1.0 and True are equal, and are not the same JSON
    if kind is dict:
        return "dict", tuple((_freeze(k), _freeze(v)) for k, v in value.items())
    if kind in (list, tuple):
        return kind.__name__, tuple(_freeze(v) for v in value)
    if hasattr(value, "response_metadata") and hasattr(value, "content"):
        # a LangChain message: the rest is bookkeeping that nobody here reads
        said = (value.type, value.content, getattr(value, "tool_calls", None))
        return kind, _freeze(said), _freeze(getattr(value, "role", None))
    pydantic = sys.modules.get("pydantic")
    if pydantic is not None and isinstance(value, pydantic.BaseModel):
        return kind, _freeze(vars(value)), _freeze(value.__pydantic_extra__)
    raise _Opaque


def freeze(value: Any) -> Hashable | None:
    """A key equal for two values exactly when their content is, or None when that is unknowable."""
    try:
        return "key", _freeze(value)
    except _Opaque:
        return None


class Memo:
    """`function`, computed once for each distinct value. What it returns must not be modified."""

    def __init__(self, function: Callable[[Any], Any]) -> None:
        self._function = function
        self._known: dict[Hashable, Any] = {}

    def __call__(self, value: Any) -> Any:
        """`function(value)`, remembered unless the value has no key."""
        key = freeze(value)
        if key is None:
            return self._function(value)
        if key not in self._known:
            self._known[key] = self._function(value)
        return self._known[key]
