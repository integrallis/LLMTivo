"""Each distinct message is written to a tape once, however many requests repeat it.

Turn 200 of an agent run quotes the 199 before it. Written out in full every time, 400 words a turn
came to 54 MB for 0.75 MB of text. So the line that first uses a message also defines it, under a
hash of its content, and later lines refer to it:

    {"ordinal": 1, "request": {"messages": [{"__llmtivo_ref__": "9f…"}]}, "shelf": {"9f…": {…}}}
    {"ordinal": 2, "request": {"messages": [{"__llmtivo_same__": 1}, …]}, "shelf": {…}}

Even a reference per message adds up, so a list that starts like the last one under the same name
just says for how long.

A definition always comes before its uses, so a tape that lost its last line still reads.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

#: The only key of a reference.
REF = "__llmtivo_ref__"

#: The only key of the marker that opens a list: how much of it is the same as last time.
SAME = "__llmtivo_same__"

#: JSON shorter than this is written in place: a reference would not be shorter.
_SMALL = 80


class Shelf:
    """The messages one tape has defined so far."""

    def __init__(self) -> None:
        self._held: dict[str, Any] = {}
        #: Names already worked out. The value is kept as well, so that its `id` stays its own.
        self._names: dict[int, tuple[Any, str | None]] = {}
        #: The last list written or read under each key.
        self._last: dict[str, list[Any]] = {}

    def _name(self, value: Any) -> str | None:
        """What to call `value` on the tape. None when it should be written in place."""
        if not isinstance(value, (str, list, dict)):
            return None
        if (known := self._names.get(id(value))) is None:
            text = json.dumps(value, separators=(",", ":"), sort_keys=True)
            # something that LOOKS like a reference is never left where it would be read as one
            small = len(text) < _SMALL and not (
                isinstance(value, dict) and (REF in value or SAME in value)
            )
            name = None if small else hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]
            known = self._names[id(value)] = (value, name)
        return known[1]

    def pack(self, request: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        """`request` with its large parts as references, and the parts not defined until now."""
        new: dict[str, Any] = {}

        def put(value: Any) -> Any:
            if (name := self._name(value)) is None:
                return value
            if name not in self._held:
                self._held[name] = new[name] = value
            return {REF: name}

        def put_all(key: str, items: list[Any]) -> list[Any]:
            before = self._last.get(key, [])
            pairs = enumerate(zip(before, items, strict=False))
            same = next(
                (n for n, (old, item) in pairs if not _alike(old, item)),
                min(len(before), len(items)),
            )
            self._last[key] = items
            return [{SAME: same}] * bool(same) + [put(item) for item in items[same:]]

        packed = {k: put_all(k, v) if isinstance(v, list) else put(v) for k, v in request.items()}
        return packed, new

    def unpack(self, request: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
        """The inverse of [pack][llmtivo.shelf.Shelf.pack]."""
        self._held.update(new)

        def take(value: Any) -> Any:
            if isinstance(value, dict) and len(value) == 1 and REF in value:
                return self._held[value[REF]]
            return value

        def take_all(key: str, items: list[Any]) -> list[Any]:
            same = 0
            if items and isinstance(items[0], dict) and items[0].keys() == {SAME}:
                same, items = items[0][SAME], items[1:]
            self._last[key] = self._last.get(key, [])[:same] + [take(item) for item in items]
            return self._last[key]

        return {k: take_all(k, v) if isinstance(v, list) else take(v) for k, v in request.items()}


def _alike(old: Any, new: Any) -> bool:
    """Whether two values are the same JSON. `1 == True`, which is not the same JSON."""
    return old is new or (old == new and repr(old) == repr(new))
