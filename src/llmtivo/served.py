"""Which model an answer says it came from.

A tape is labelled with the model that was ASKED for. `gpt-4o-mini` is an alias, and what is behind
it can change without the name changing. Most providers name the release that answered, and answers
are recorded whole, so it is read from there: tapes made before this module existed have it too.

It is what the provider, or the library in between, reported. Some repeat the name they were asked
for, and some say nothing, in which case the release is unknown and is not guessed at.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from llmtivo.cassette import Interaction

#: What providers and frameworks call it.
_NAMES = ("model_name", "modelVersion", "model_version", "model")

#: What an answer may be wrapped in. Nothing else is searched: a `model` in what the model SAID, or
#: in the arguments of a tool call, is not this.
_WRAPPERS = ("body", "sse", "line", "data", "fields", "response", "message", "response_metadata")

#: What a dated release adds to the name of its alias.
_DATE = re.compile(r"[-@]\d{3,}[\d-]*")

#: Requested model -> the releases that answered for it.
Releases = dict[str, set[str]]


def served(response: Any) -> str:
    """The model a recorded answer names as its author. Empty when it names none."""
    if isinstance(response, list):  # a stream: some say it only in one event
        return next((name for item in response if (name := served(item))), "")
    if not isinstance(response, dict):
        return ""
    for key in _NAMES:
        if isinstance(own := response.get(key), str) and own:
            return own
    return next((name for key in _WRAPPERS if (name := served(response.get(key)))), "")


def differs(requested: str, name: str) -> bool:
    """Whether `name` says more than was asked for. A router's prefix is not a difference."""
    return bool(name) and not f"/{requested}".endswith(f"/{name}")


def releases(items: Iterable[Interaction]) -> Releases:
    """Every release named on a tape, by the model that was asked for."""
    found: Releases = {}
    for item in items:
        if item.model and (name := served(item.response)):
            found.setdefault(item.model, set()).add(name)
    return found


def _same(a: str, b: str) -> bool:
    """Whether two names can be of one release: `gpt-4o-mini` may well have been the
    `gpt-4o-mini-2024-07-18` that is named in full next time."""
    short, full = sorted((a.rpartition("/")[2], b.rpartition("/")[2]), key=len)
    dated = full.startswith(short) and _DATE.fullmatch(full[len(short) :])
    return short == full or bool(dated)


def moved(before: Releases, now: Releases) -> list[tuple[str, str, str]]:
    """(requested, old releases, new ones) for each model answered by one it was not before."""
    changes = []
    for model in sorted(before.keys() & now.keys()):
        new = sorted(n for n in now[model] if not any(_same(n, old) for old in before[model]))
        if new:
            changes.append((model, ", ".join(sorted(before[model])), ", ".join(new)))
    return changes
