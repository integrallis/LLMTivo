"""What goes on the tape for a request: JSON, with nothing secret in it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from llmtivo.memo import Memo

if TYPE_CHECKING:
    from llmtivo.redact import Redactor


class Storable:
    """Turns requests into what a tape may hold, working each repeated message out once."""

    def __init__(self, redactor: Redactor) -> None:
        self._redactor = redactor
        self._part = Memo(self._store)

    def _store(self, value: Any) -> Any:
        try:
            plain = _plain(value)
        except Exception:  # never worth failing a recording over
            plain = repr(value)
        return self._redactor.nested(plain)

    def __call__(self, request: Mapping[str, Any]) -> dict[str, Any]:
        """`request` as the tape will hold it."""
        return {
            self._redactor.text(str(key)): [self._part(item) for item in value]
            if isinstance(value, (list, tuple))
            else self._part(value)
            for key, value in request.items()
            if not self._redactor.drops(key)
        }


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
