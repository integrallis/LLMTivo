"""What changed between two requests, in a few lines a person can act on."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

from llmtivo.keys import NOT_ASKED
from llmtivo.keys_v1 import normalize

#: New on every run, and no part of a fingerprint.
_IDS = frozenset({"id", "call_id", "tool_call_id"})

#: How much of a long string to show on each side of the first difference.
_AROUND = 30


class _Nothing:
    def __repr__(self) -> str:
        return "(nothing)"


_NOTHING = _Nothing()


def _walk(old: Any, new: Any, path: str) -> Iterator[tuple[str, Any, Any]]:
    """Every place `old` and `new` differ, as deep as they are alike."""
    if isinstance(old, dict) and isinstance(new, dict):
        for key in [*old, *(k for k in new if k not in old)]:
            if key not in _IDS and (path or key not in NOT_ASKED):
                where = f"{path}.{key}" if path else str(key)
                yield from _walk(old.get(key, _NOTHING), new.get(key, _NOTHING), where)
    elif isinstance(old, list) and isinstance(new, list):
        for i in range(max(len(old), len(new))):
            before, after = (side[i] if i < len(side) else _NOTHING for side in (old, new))
            yield from _walk(before, after, f"{path}[{i}]")
    elif isinstance(old, str) and isinstance(new, str):
        if normalize(old) != normalize(new):
            yield path, normalize(old), normalize(new)
    elif old != new:
        yield path, old, new


def _excerpt(value: Any, start: int) -> str:
    text = value if isinstance(value, str) else repr(value)
    lo, hi = max(0, start - _AROUND), start + _AROUND
    cut = ("…" if lo else "") + text[lo:hi] + ("…" if hi < len(text) else "")
    return repr(cut) if isinstance(value, str) else cut


def _line(path: str, old: Any, new: Any) -> str:
    start = 0
    if isinstance(old, str) and isinstance(new, str):
        pairs = enumerate(zip(old, new, strict=False))
        start = next((i for i, (a, b) in pairs if a != b), min(len(old), len(new)))
    return f"{path}: {_excerpt(old, start)} → {_excerpt(new, start)}"


def places(old: Any, new: Any) -> list[str]:
    """Where `old` and `new` differ, without saying what is there."""
    return [path for path, _, _ in _walk(old, new, "")]


def differences(
    old: Any, new: Any, *, limit: int = 3, view: Callable[[Any], Any] = lambda value: value
) -> list[str]:
    """The first `limit` differences, one per line. `view` is applied to both sides first."""
    found = [_line(*found) for found in _walk(view(old), view(new), "")]
    more = len(found) - limit
    return found[:limit] + ([f"… and {more} more"] if more > 0 else [])
