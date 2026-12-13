"""Which recording, if any, answers a call.

Order ADDRESSES an interaction and the fingerprint VALIDATES it. Everything that follows from that
is here: claiming a recording exactly once, recovering one that arrived out of order, and telling a
question the tape never held (a miss) from one it holds a stale answer to (a drift).
"""

from __future__ import annotations

import threading
import warnings
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from llmtivo.keys import VERSION, fingerprint, fingerprint_v1
from llmtivo.modes import CassetteMiss, FingerprintDrift, Mode

if TYPE_CHECKING:
    from llmtivo.cassette import Cassette, Interaction


class LegacyTapeWarning(UserWarning):
    """An old tape answered a call whose request says more than the old fingerprint could see."""


class Asked:
    """One request, and its fingerprint under each algorithm a tape may have used."""

    def __init__(self, request: dict[str, Any], scrub: Callable[[Any], Any]) -> None:
        self.request = request
        self.fingerprint = fingerprint(request, scrub)
        self._v1: str | None = None

    @property
    def v1(self) -> str:
        """The fingerprint llmtivo 0.1 would have given this request."""
        if self._v1 is None:
            # a seam that has since learned to describe a call better supplies its old description
            self._v1 = fingerprint_v1(getattr(self.request, "legacy", self.request))
        return self._v1

    def answered_by(self, item: Interaction) -> bool:
        """Whether `item` was recorded for this question."""
        return item.fingerprint == (self.v1 if item.fp < VERSION else self.fingerprint)


@dataclass(frozen=True)
class Decision:
    """Where one call's answer comes from: a recorded interaction, or None meaning perform it."""

    ordinal: int
    asked: Asked
    item: Interaction | None


@dataclass
class Stats:
    """What happened during a test — asserted on in CI, printed in the summary."""

    replayed: int = 0
    recorded: int = 0
    drifted: int = 0
    #: Recorded interactions the run never reached — the tape is longer than the code.
    unplayed: int = 0

    @property
    def total(self) -> int:
        """Every call answered, from either source."""
        return self.replayed + self.recorded


class Playback:
    """One run's progress through one tape: what it has asked, and what it was answered with."""

    def __init__(
        self,
        cassette: Cassette,
        mode: Mode,
        *,
        scrub: Callable[[Any], Any],
        on_drift: Callable[[str, str, str], None],
    ) -> None:
        self.cassette = cassette
        self.mode = mode
        self.stats = Stats()
        #: Every refusal so far. An application's own `except Exception` can swallow the exception;
        #: it cannot swallow this, so a test that should have failed still can.
        self.violations: list[Exception] = []
        self._scrub = scrub
        self._on_drift = on_drift
        self._ordinal = 0
        self._lock = threading.RLock()
        #: What this run has been answered with, by the order it asked.
        self._played: dict[int, Interaction] = {}
        #: Recordings nothing has asked for yet. Each answers exactly one call.
        self._waiting: list[Interaction] | None = None
        self._warned = False

    @property
    def unplayed(self) -> int:
        """Recorded interactions the run has not reached."""
        return len(self._pool)

    @property
    def _pool(self) -> list[Interaction]:
        if self._waiting is None:
            self._waiting = list(self.cassette.load()) if self.mode.may_replay else []
        return self._waiting

    def _refuse(self, error: Exception) -> Exception:
        self.violations.append(error)
        return error

    def decide(self, request: dict[str, Any]) -> Decision:
        """Where this call's answer comes from — the shared decision for both sync and async.

        Kept in ONE place on purpose: two copies of this branching would drift, and the async copy
        is the one nobody exercises until it matters.

        Held under one lock throughout because real pipelines fan out — a thread pool over stories,
        an `asyncio.gather` over candidates — and two drifts at once would otherwise interleave."""
        asked = Asked(request, self._scrub)
        with self._lock:
            self._ordinal += 1
            ordinal = self._ordinal
            if self.mode.may_replay:
                if (item := self._claim(ordinal, asked)) is not None:
                    self.stats.replayed += 1
                    self._played[ordinal] = replace(item, ordinal=ordinal)
                    return Decision(ordinal, asked, item)
                self._unanswered(ordinal, asked)
            if not self.mode.may_record:
                raise self._refuse(
                    CassetteMiss(
                        f"{self.cassette.test_id} call #{ordinal}: mode {self.mode} cannot record"
                    )
                )
            return Decision(ordinal, asked, None)

    def _claim(self, ordinal: int, asked: Asked) -> Interaction | None:
        """The recording that answers this question, consumed so nothing serves it twice.

        The one at `ordinal` wins when its fingerprint matches — order is still the primary
        address, which is what keeps two identical prompts (best-of-N) mapped to their two
        DIFFERENT responses. Otherwise any UNCONSUMED interaction with the same fingerprint is
        taken, which is how a concurrent run recovers: a call that was ordinal 3 while recording
        can be ordinal 5 while replaying purely because a thread was scheduled differently, and
        serving position 5's answer to it would be wrong in a way nothing downstream could detect.

        Caller holds the lock.
        """
        fallback: int | None = None
        for index, item in enumerate(self._pool):
            if item.ordinal == ordinal and asked.answered_by(item):
                return self._serve(index, asked)
            if fallback is None and asked.answered_by(item):
                fallback = index
        return None if fallback is None else self._serve(fallback, asked)

    def _serve(self, index: int, asked: Asked) -> Interaction:
        item = self._pool.pop(index)
        if item.fp < VERSION and asked.v1 != asked.fingerprint and not self._warned:
            self._warned = True
            warnings.warn(
                f"{self.cassette.test_id}: this tape predates fingerprints that cover system "
                f"prompts, tool calls and response schemas, so a change to those would not be "
                f"noticed here. Re-record it to have them checked.",
                LegacyTapeWarning,
                stacklevel=2,
            )
        return item

    def _unanswered(self, ordinal: int, asked: Asked) -> None:
        """Nothing on the tape answers this question, at this position or anywhere else."""
        stale = next((i for i in self._pool if i.ordinal == ordinal), None)
        if stale is not None:
            # STALE. The tape answers a question this code no longer asks, so it is not evidence
            # of anything — order ADDRESSES an interaction, the fingerprint VALIDATES it. (When the
            # recording at this position has already been served, this is a miss and not a drift.)
            self.stats.drifted += 1
            if self.mode.strict:
                raise self._refuse(
                    FingerprintDrift(
                        f"{self.cassette.test_id} call #{ordinal}: recorded for request "
                        f"{stale.fingerprint}, now asked {asked.fingerprint} — the prompt changed, "
                        f"so the recorded response is no longer an answer to it. Re-record this "
                        f"test."
                    )
                )
            self._on_drift(self.cassette.test_id, stale.fingerprint, asked.fingerprint)
            # the tail replies to an abandoned branch. What THIS run was already answered with does
            # not, wherever on the old tape it came from, so it stays and takes its new position
            self._pool.clear()
            self.cassette.rewrite(self._in_order())
        if self.mode.strict:
            raise self._refuse(
                CassetteMiss(
                    f"{self.cassette.test_id} call #{ordinal} has no recording "
                    f"({len(self.cassette)} on tape). Re-record this test; replay mode will not "
                    f"call a paid model to cover a missing cassette."
                )
            )

    def _in_order(self) -> list[Interaction]:
        return [self._played[n] for n in sorted(self._played)]

    def add(self, interaction: Interaction) -> None:
        """Put a newly recorded interaction on the tape."""
        with self._lock:
            self.cassette.append(interaction)
            self._played[interaction.ordinal] = interaction
            self.stats.recorded += 1

    def finish(self) -> None:
        """Leave a tape that replays the run which just ended."""
        self.stats.unplayed = self.unplayed  # stamped for the run report
        if not self.stats.recorded:
            return
        if self.mode is not Mode.RECORD:
            # calls were added to an existing tape: number it by the run that just succeeded, with
            # anything it did not reach kept at the end
            played = self._in_order()
            last = self._ordinal
            rest = [replace(item, ordinal=last + n) for n, item in enumerate(self._pool, 1)]
            if self.cassette.load() != played + rest:
                self.cassette.rewrite(played + rest)
        if not self.cassette.staged:  # a staged tape is compacted once, by `commit`
            self.cassette.compact()
