"""The recorder — one test's tape, and the decision of where each call's answer comes from.

This is the way in to the state machine, deliberately kept away from the interception machinery so it can be
tested without patching anything: give it a request and a callable that would perform the real call,
and it returns the response plus a record of where that response came from.

The work is done by three parts that know nothing of each other's business: [llmtivo.playback] finds
the recording that answers a call, [llmtivo.replies] turns it back into what the caller expects, and
[llmtivo.taking] records a call that had to be performed.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Sequence
from typing import Any

from llmtivo.cassette import FAILED, Cassette, Interaction
from llmtivo.codec import AUTO, IDENTITY, Codec
from llmtivo.keys import Fingerprinter
from llmtivo.modes import Mode, resolve
from llmtivo.nesting import serving
from llmtivo.normalizers import Normalizer  # noqa: TC001 - part of the public signatures
from llmtivo.playback import Decision, LegacyTapeWarning, Playback, Stats
from llmtivo.redact import Redactor, env_secrets
from llmtivo.replies import Outcome, Replay, aplay, as_stream, outcome_of, play, reply
from llmtivo.served import moved, releases
from llmtivo.storable import Storable
from llmtivo.store import CassetteStore  # noqa: TC001 - runtime protocol, not just a hint
from llmtivo.taking import Take, Writer

__all__ = ["AUTO", "IDENTITY", "Codec", "LegacyTapeWarning", "Outcome", "Recorder", "Stats"]


class Recorder:
    """Serves one test's model calls from tape, from the network, or refuses."""

    def __init__(
        self,
        store: CassetteStore,
        test_id: str,
        mode: Mode = Mode.RECORD_NEW,
        *,
        on_drift: Callable[[str, str, str], None] | None = None,
        secrets: Sequence[str | None] = (),
        redact: Callable[[str], str] | None = None,
        normalizers: Iterable[Normalizer] = (),
        staged: bool = False,
    ) -> None:
        """`secrets` adds to the credentials found in the environment; `redact` gets every string
        about to be written. `normalizers` name what differs between two runs of the same question,
        see [llmtivo.normalizers]. `staged` keeps the existing tape until `commit()` — for an owner that
        will call it."""
        redactor = Redactor([*secrets, *env_secrets()], redact)
        storable = Storable(redactor)
        self.cassette = Cassette(store, test_id, staged=staged)
        self.requested_mode = mode
        self.mode = resolve(mode, self.cassette.exists())
        self.on_drift = on_drift
        self._playback = Playback(
            self.cassette,
            self.mode,
            fingerprint=Fingerprinter(redactor.value, normalizers),
            storable=storable,
            on_drift=self._drifted,
        )
        self._writer = Writer(self._playback, redactor, storable)
        #: Tool names whose EFFECT is the point, not their result — they RUN on replay.
        #:
        #: A tool's recorded result is not its effect. MEASURED in a downstream whole-build tape:
        #: `write_file` replayed "Updated file …" and no file appeared, so the pass that asks the
        #: DISK saw an empty sandbox, appended a nudge present in no recording, and every later
        #: prompt drifted — a tape that could never replay, and a build that handed its compiler
        #: nothing. langchain.py states the reason to tape a tool: "a tool that hits an API is
        #: billed and non-deterministic". A local file tool is neither, so it should just run.
        #:
        #: Empty by default: taping everything remains the behaviour until a caller says otherwise.
        self.local_tools: set[str] = set()
        if self.mode is Mode.RECORD:
            # a re-record starts from nothing: half-overwritten tape is worse than no tape
            self.cassette.truncate()

    @property
    def stats(self) -> Stats:
        """What has happened so far."""
        return self._playback.stats

    @property
    def violations(self) -> list[Exception]:
        """Every refusal so far, including any the application caught and ignored."""
        return self._playback.violations

    @functools.cached_property
    def predates_retrievers(self) -> bool:
        """Whether this replays a tape made by 0.1, which did not record them."""
        return self.mode.may_replay and any(item.fp == 1 for item in self.cassette.load())

    def _drifted(self, test_id: str, recorded: str, asked: str) -> None:
        if self.on_drift:
            self.on_drift(test_id, recorded, asked)

    def _is_local_tool(self, request: dict[str, Any]) -> bool:
        """Is this a tool the caller declared local? A model call has no `tool` key and never matches."""
        name = request.get("tool")
        return bool(name) and name in self.local_tools

    def _take(self, decision: Decision, codec: Codec, notes: dict[str, Any] | None = None) -> Take:
        return Take(decision, codec, notes, self, self._is_local_tool(decision.asked.request))

    def _answer(self, item: Interaction, codec: Codec, via: Replay | None) -> Any:
        outcome = outcome_of(item, codec)
        if via is None:
            return reply(outcome)
        with serving(self):
            return via(outcome)

    # ---- the entry points ----------------------------------------------------------------

    def call(
        self,
        request: dict[str, Any],
        perform: Callable[[], Any],
        *,
        codec: Codec = AUTO,
        via: Replay | None = None,
        notes: dict[str, Any] | None = None,
    ) -> Any:
        """Answer one model call. `perform` runs ONLY when the mode permits the network.

        `notes` are stored with the recording, read once the call has finished; `via` turns the
        recorded outcome into the caller's answer. Both exist for framework seams."""
        if self.mode is Mode.OFF:
            return perform()
        decision = self._playback.decide(request)
        if decision.item is not None:
            if self._is_local_tool(request):
                # RUN it. The ordinal is already consumed so the sequence stays aligned, but the
                # side effect must actually happen or everything downstream is built on a lie.
                return perform()
            return self._answer(decision.item, codec, via)
        take = self._take(decision, codec, notes)
        try:
            with take.performing():
                response = perform()
        except Exception as exc:
            self._writer.failure(take, exc)
            raise
        return self._writer.returned(take, response, prefer="sync")

    async def acall(
        self,
        request: dict[str, Any],
        perform: Callable[[], Any],
        *,
        codec: Codec = AUTO,
        via: Replay | None = None,
        notes: dict[str, Any] | None = None,
    ) -> Any:
        """The async twin of [call][llmtivo.recorder.Recorder.call].

        A coroutine cannot be recorded — it has to be AWAITED first, and the awaited value is what
        goes on the tape. Routing an async client through the sync path records the coroutine object
        itself, which fails to serialise and leaves the call never awaited."""
        if self.mode is Mode.OFF:
            return await perform()
        decision = self._playback.decide(request)
        if decision.item is not None:
            if self._is_local_tool(request):
                return await perform()  # see `call`
            answer = self._answer(decision.item, codec, via)
            if via is not None and inspect.isawaitable(answer):
                with serving(self):
                    return await answer
            return answer
        take = self._take(decision, codec, notes)
        try:
            with take.performing():
                response = await perform()
        except Exception as exc:
            self._writer.failure(take, exc)
            raise
        return self._writer.returned(take, response, prefer="async")

    def stream(
        self,
        request: dict[str, Any],
        perform: Callable[[], Iterable[Any]],
        *,
        codec: Codec = AUTO,
        via: Replay | None = None,
    ) -> Iterator[Any]:
        """Answer one STREAMED model call, chunk by chunk.

        A streaming entry point returns a generator, and a generator is not a response — recording
        its return value puts a generator OBJECT on the tape, and replay hands back something that
        yields nothing. The chunks are what happened, so the chunks are what gets recorded.

        Chunks are yielded THROUGH as they arrive rather than collected first, so a streamed test
        still observes streaming (a token-at-a-time UI, an early `break`) instead of one late burst.
        A consumer that abandons the stream early records only what it actually consumed: the tape
        is an account of the run, not of what the provider was prepared to send.
        """
        if self.mode is Mode.OFF:
            yield from perform()
            return
        decision = self._playback.decide(request)
        if decision.item is None:
            take = self._take(decision, codec)
            self._writer.begin(take)
            yield from self._writer.tee(take, iter(perform()))
            return
        outcome = as_stream(outcome_of(decision.item, codec))
        source = play(outcome) if via is None else iter(via(outcome))
        try:
            while True:
                with serving(self):
                    try:
                        chunk = next(source)
                    except StopIteration:
                        return
                yield chunk
        finally:
            if callable(close := getattr(source, "close", None)):
                close()

    async def astream(
        self,
        request: dict[str, Any],
        perform: Callable[[], AsyncIterator[Any]],
        *,
        codec: Codec = AUTO,
        via: Replay | None = None,
    ) -> AsyncIterator[Any]:
        """The async twin of [stream][llmtivo.recorder.Recorder.stream]."""
        if self.mode is Mode.OFF:
            async for chunk in perform():
                yield chunk
            return
        decision = self._playback.decide(request)
        if decision.item is None:
            take = self._take(decision, codec)
            self._writer.begin(take)
            source = self._writer.atee(take, perform().__aiter__())
        else:
            outcome = as_stream(outcome_of(decision.item, codec))
            source = aplay(outcome) if via is None else via(outcome)
        try:
            while True:
                # `atee` marks its own live source, so this only covers replay
                with serving(self) if decision.item is not None else contextlib.nullcontext():
                    try:
                        chunk = await source.__anext__()
                    except StopAsyncIteration:
                        return
                yield chunk
        finally:
            await source.aclose()  # type: ignore[attr-defined]

    # ---- finishing -----------------------------------------------------------------------

    @property
    def unplayed(self) -> int:
        """Recorded interactions the run never reached — live, not only after `finish()`."""
        return self._playback.unplayed

    @property
    def all_played(self) -> bool:
        """Whether the run reached every interaction on the tape.

        The mirror of a cassette miss. A miss says the code asks something the tape lacks; an
        UNPLAYED interaction says the tape holds an answer the code stopped asking for. Both mean
        tape and code have diverged, and this library's whole position is that divergence must not
        pass quietly. Read after the run — `finish()` records the count on [Stats][llmtivo.recorder.Stats].
        """
        return self.unplayed == 0

    def moved(self) -> list[tuple[str, str, str]]:
        """(requested, before, now) for each model a different release answered for than the one on
        the tape being re-recorded. Ask before `commit` or `discard`."""
        before = releases(self.cassette.superseded())
        return moved(before, releases(self.cassette.load())) if before else []

    def discard(self) -> None:
        """Throw away what THIS recorder recorded — for a run that failed partway.

        A recording that never finished would be reported by `exists()` as a real tape, and the next
        RECORD_NEW would resolve to REPLAY and miss. Whatever was on the tape before this run is put
        back: one flaky assertion during a re-record must not cost a committed cassette."""
        self.cassette.rollback()

    def finish(self) -> None:
        """Call when the recorded block ends CLEANLY — tidies a freshly recorded tape.

        Only after a clean finish: compacting a tape whose recording died halfway would rewrite a
        partial cassette as if it were complete."""
        self._writer.settle_all()
        self._playback.finish()

    def commit(self) -> None:
        """Finish, and put a staged recording in place. For the owner of the whole test."""
        self.finish()
        self.cassette.mark("")  # part of the tape may come from a run that failed
        self.cassette.commit()

    def settle(self) -> None:
        """Record the streams that are still open, as far as they got."""
        self._writer.settle_all()

    @property
    def incomplete(self) -> bool:
        """Whether a call was made that is not on the tape. Replaying it would stop there, with a
        miss, rather than end the way this run did."""
        return self._playback.unwritten > 0

    def commit_failed(self, *, overwrite: bool) -> bool:
        """Keep a staged recording although its test failed, marked as such. Says whether it did.

        Discards it instead when nothing was recorded, since an empty recording would delete the
        tape, when it is `incomplete`, and when there is a tape already, unless told to `overwrite`
        it."""
        self.finish()  # first: it records streams the test left open
        nothing = not self.stats.recorded
        if nothing or self.incomplete or (self.cassette.recorded_before and not overwrite):
            self.discard()
            return False
        self.cassette.mark(FAILED)
        self.cassette.commit()
        return True
