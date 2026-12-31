"""A cassette — the recorded model calls for ONE test, over a pluggable [store][llmtivo.store].

## Keying, and the drift problem

An interaction is addressed by **call ORDER within its test**: `ordinal` 1, 2, 3… That choice is
deliberate and it is the opposite of what an HTTP-level recorder does.

Keying on a hash of the request is exact, and useless in practice: editing one word of a prompt
invalidates every cassette that prompt appears in, and prompts get edited constantly. Ordinal keying
survives prompt edits entirely — which is the whole point of recording model output rather than
mocking it.

The cost is that ordinal keying cannot, by itself, notice that the code changed underneath the
recording: reorder two calls and each silently replays the other's response. So every interaction
also stores a `fingerprint` of the request it was recorded for. Playback compares, and a mismatch is
reported rather than swallowed — see [llmtivo.keys.fingerprint]. Order gives resilience; the
fingerprint gives honesty. Neither alone is enough.
"""

from __future__ import annotations

import hashlib
import json
import re
import warnings
from dataclasses import dataclass, field, fields, replace
from typing import Any

from llmtivo.served import differs, releases
from llmtivo.shelf import Shelf
from llmtivo.store import PARTIAL, CassetteStore

#: Written on every interaction. Bumped when the on-disk record shape changes incompatibly.
SCHEMA = 3

#: The `outcome` of a recording kept although its test failed.
FAILED = "failed"

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]+")

#: Longest name kept whole. Filesystems stop at 255 bytes, and the store adds a suffix.
_MAX_NAME = 200


class UnsupportedTape(RuntimeError):
    """The tape was written by a newer llmtivo than this one."""


def _flat(test_id: str) -> str:
    return _UNSAFE.sub("_", test_id).strip("_")


def test_id_to_name(test_id: str) -> str:
    """A pytest nodeid → one flat, filesystem-safe cassette name.

    Flat rather than nested: `tests/unit/test_x.py::TestY::test_z` becomes a single name, so a
    cassette directory can be listed and diffed at a glance instead of walked. Flattening can make
    two ids the same (`test_x[a]` and `test_x_a`), so whenever it changes one, a short hash of the
    real id is added.
    """
    flat = _flat(test_id)
    if flat == test_id and len(flat) <= _MAX_NAME:
        return flat
    digest = hashlib.sha256(test_id.encode("utf-8")).hexdigest()[:8]
    return f"{flat[: _MAX_NAME - 9]}-{digest}"


def names_of(test_id: str) -> tuple[str, str]:
    """What this test's tape is called, and what it was called before 0.2."""
    former = _flat(test_id)
    return test_id_to_name(test_id), former if len(former) <= _MAX_NAME else ""


@dataclass(frozen=True)
class Interaction:
    """One recorded model call."""

    ordinal: int
    fingerprint: str
    request: dict[str, Any]
    response: Any
    model: str = ""
    provider: str = ""
    recorded_at: str = ""
    latency_ms: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)
    #: The exception the call raised, when it raised one. See [llmtivo.errors].
    error: dict[str, Any] | None = None
    #: Absent from tapes older than 0.2, which is what the 1s mean.
    schema: int = 1
    #: Which [fingerprint][llmtivo.keys] algorithm made `fingerprint`.
    fp: int = 1
    #: How the test ended, on the FIRST interaction only and only when it failed: it speaks for the
    #: whole tape. A field rather than a header line, because 0.2.0 ignores one and not the other.
    outcome: str = ""

    def to_line(self, shelf: Shelf | None = None) -> str:
        """Raises `TypeError` for a response that is not JSON: a codec's job, not `repr`'s.

        With a `shelf`, what earlier lines of the tape already hold is referred to, not repeated."""
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        if self.error is None:
            del data["error"]
        if not self.outcome:
            del data["outcome"]
        if shelf is not None:
            data["request"], data["shelf"] = shelf.pack(self.request)
            data["schema"] = SCHEMA
        return json.dumps(data, separators=(",", ":"))  # in the order the provider sent

    @staticmethod
    def from_line(line: str) -> Interaction:
        """One line of a tape. Refuses a format newer than this version understands."""
        return _from_data(json.loads(line), Shelf())


def _from_data(data: dict[str, Any], shelf: Shelf) -> Interaction:
    if data.get("schema", 1) > SCHEMA:
        raise UnsupportedTape(
            f"this tape uses format {data['schema']} and this llmtivo reads up to {SCHEMA} — "
            f"upgrade llmtivo"
        )
    known = {f.name for f in fields(Interaction)}
    item = {k: v for k, v in data.items() if k in known}
    return Interaction(**{**item, "request": shelf.unpack(item["request"], data.get("shelf", {}))})


def _read(lines: list[str], shelf: Shelf) -> list[Interaction]:
    return [_from_data(json.loads(line), shelf) for line in lines]


class Cassette:
    """The recorded interactions for one test.

    With `staged=True`, everything is written to one side and the existing tape is not touched until
    [commit][llmtivo.cassette.Cassette.commit]. A recording that fails, or is killed, then costs
    nothing. It needs an owner who WILL commit, which the pytest plugin is and a bare `Recorder` is
    not, so it is off by default and writes go straight to the tape.
    """

    def __init__(self, store: CassetteStore, test_id: str, *, staged: bool = False) -> None:
        self.store = store
        self.test_id = test_id
        self.name = test_id_to_name(test_id)
        self.staged = staged
        self._loaded: list[Interaction] | None = None
        #: What the lines written or read so far define.
        self._shelf = Shelf()
        self._compacted = True
        #: The tape's lines before this run wrote to it. None until it does.
        self._before: list[str] | None = None
        #: The name reads and writes go to.
        self._active = self.name
        _, former = names_of(test_id)
        if former not in ("", self.name) and not store.exists(self.name) and store.exists(former):
            self._active = former
        self._source = self._active

    # ---- reading -------------------------------------------------------------------------

    def exists(self) -> bool:
        """Whether this test has a tape."""
        return self.store.exists(self._active)

    def load(self) -> list[Interaction]:
        """Every interaction in recorded order (cached — a cassette is immutable while replaying)."""
        if self._loaded is None:
            self._shelf = Shelf()
            self._loaded = _read(self.store.read_lines(self._active), self._shelf)
        return self._loaded

    def superseded(self) -> list[Interaction]:
        """What the tape held before this run wrote to it. Nothing if it has not, or if that could
        not be read, which is no reason to fail a run that is replacing it."""
        try:
            return _read(self._before or [], Shelf())
        except (ValueError, KeyError, TypeError, UnsupportedTape):
            return []

    def __len__(self) -> int:
        return len(self.load())

    @property
    def recorded_before(self) -> bool:
        """Whether there is a tape that committing a staged recording would supersede."""
        return self.store.exists(self._source)

    @property
    def outcome(self) -> str:
        """How the test ended when this was recorded: `FAILED`, or empty."""
        return next((item.outcome for item in self.load() if item.outcome), "")

    # ---- writing -------------------------------------------------------------------------

    def _begin(self, *, keep: bool) -> None:
        """Get ready to write, once, remembering what was there."""
        if self._before is not None:
            return
        try:
            self._before = self.store.read_lines(self._source)
        except Exception:
            if keep:
                raise
            self._before = []  # an unreadable tape is a reason to re-record, not an obstacle to it
        self._active = self.name + (PARTIAL if self.staged else "")
        if self._source == self._active and keep:
            return
        if not self.staged:
            self._note_former()
        self.store.delete(self._active)
        if keep:
            for line in self._before:
                self.store.append_line(self._active, line)
        else:
            self._loaded = []

    def append(self, interaction: Interaction) -> None:
        """Append one interaction, durably — a crashed recording keeps everything already written."""
        try:
            # first: a response that cannot be written must change nothing
            line = interaction.to_line(self._shelf)
            self._begin(keep=True)
            self.store.append_line(self._active, line)
        except BaseException:
            self._shelf = Shelf()  # it may say the tape defines what was never written
            raise
        self._compacted = False
        if self._loaded is not None:
            self._loaded.append(interaction)

    def rewrite(self, interactions: list[Interaction]) -> None:
        """Replace the whole tape."""
        self._begin(keep=False)
        self.store.delete(self._active)
        self._loaded = []
        self._shelf = Shelf()
        for interaction in interactions:
            self.append(interaction)

    def truncate(self) -> None:
        """Drop the cassette, so a re-record starts clean rather than half-overwritten."""
        self.rewrite([])

    def compact(self) -> None:
        """Rewrite the tape as compactly as the store can, if anything was added since last time."""
        if not self._compacted:
            self.store.compact(self._active)
            self._compacted = True

    def mark(self, outcome: str) -> None:
        """Say how the test ended, on a tape this run wrote to. One it only read is left alone."""
        if self._before is None:
            return
        items = self.load()
        marks = [outcome if n == 0 else "" for n in range(len(items))]
        if [item.outcome for item in items] != marks:
            pairs = zip(items, marks, strict=True)
            self.rewrite([replace(item, outcome=mark) for item, mark in pairs])

    def commit(self) -> None:
        """Put a staged recording in place of the tape. An empty one means the test stopped calling."""
        if not self.staged or self._before is None:
            return
        if self.store.exists(self._active):
            self.compact()
            self._move(self._active, self.name)
        else:
            self.store.delete(self.name)
        self._note_former()
        self._settle(self.name)

    def rollback(self) -> None:
        """Undo everything this run wrote."""
        if self._before is None:
            return
        self.store.delete(self._active)
        if self._source == self._active:  # written in place, so the old lines have to go back
            for line in self._before:
                self.store.append_line(self._active, line)
            self.store.compact(self._active)
        self._settle(self._source)

    def _note_former(self) -> None:
        """Say that this test's tape has a new name. The old file is left alone: under the old
        naming it may equally have belonged to another test."""
        if self._source != self.name and self.store.exists(self._source):
            warnings.warn(
                f"{self.test_id} is now recorded as {self.name}. Its former tape, {self._source}, "
                f"can be deleted once no other test uses it.",
                stacklevel=2,
            )

    def _move(self, source: str, target: str) -> None:
        replace = getattr(self.store, "replace", None)
        if callable(replace):
            replace(source, target)
            return
        lines = self.store.read_lines(source)
        self.store.delete(target)
        for line in lines:
            self.store.append_line(target, line)
        self.store.delete(source)

    def _settle(self, name: str) -> None:
        self._active = self._source = name
        self._before = self._loaded = None
        self._shelf = Shelf()
        self._compacted = True

    # ---- inspection ----------------------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        """What is on the tape, for reporting."""
        items = self.load()
        return {
            "test_id": self.test_id,
            "name": self.name,
            "interactions": len(items),
            "bytes": self.store.size_bytes(self._active),
            "models": sorted({i.model for i in items if i.model}),
            "served": {
                model: named
                for model, names in releases(items).items()
                if (named := sorted(name for name in names if differs(model, name)))
            },
            "outcome": self.outcome,
        }
