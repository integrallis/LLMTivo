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
    from llmtivo.cassette import Cassette, Interaction

#: What providers and frameworks call it.
_NAMES = ("model_name", "modelVersion", "model_version", "model")

#: What an answer may be wrapped in. Nothing else is searched: a `model` in what the model SAID, or
#: in the arguments of a tool call, is not this.
_WRAPPERS = ("body", "sse", "line", "data", "fields", "response", "message", "response_metadata")

#: What a provider's answer has beside the model. A dict or an object that merely HAS a `model`, like
#: the `Car(make, model)` an application asked for, is what was said and not who said it.
_ANSWERS = frozenset(
    {"choices", "usage", "output", "object", "data", "results", "stop_reason", "done"}
)

#: Where nothing but a provider's own words can be.
_TRUSTED = frozenset({"body", "sse", "line", "response_metadata"})

#: What a dated release adds to the name of its alias.
_DATE = re.compile(r"[-@]\d{3,}[\d-]*")

#: Requested model -> the releases that answered for it.
Releases = dict[str, set[str]]


def _own_name(answer: dict[str, Any]) -> str:
    names = (answer.get(key) for key in _NAMES)
    return next((name for name in names if isinstance(name, str) and name), "")


def served(response: Any, *, trusted: bool = False) -> str:
    """The model a recorded answer names as its author. Empty when it names none."""
    if isinstance(response, list):  # a stream: some say it only in one event
        return next(filter(None, (served(item, trusted=trusted) for item in response)), "")
    if not isinstance(response, dict):
        return ""
    if (trusted or not _ANSWERS.isdisjoint(response)) and (name := _own_name(response)):
        return name
    inner = (served(response.get(k), trusted=trusted or k in _TRUSTED) for k in _WRAPPERS)
    return next(filter(None, inner), "")


def same_model(a: str, b: str) -> bool:
    """Whether two names differ by no more than a provider's prefix, as in `openai/gpt-4o`,
    `openai:gpt-4o` and `gpt-4o`."""
    a, b = (f"/{name.replace(':', '/')}" for name in (a, b))
    return a.endswith(b) or b.endswith(a)


def differs(requested: str, name: str) -> bool:
    """Whether `name` says more than was asked for."""
    return bool(name) and not same_model(requested, name)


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


def moved_on(cassette: Cassette) -> list[tuple[str, str, str]]:
    """What `moved` between a tape and the recording that is about to take its place."""
    before = releases(cassette.superseded())
    return moved(before, releases(cassette.load())) if before else []
