"""Which intercepted call is the OUTERMOST one — the only one that gets recorded.

Public APIs are layered: `embed_query` calls `embed_documents`, `stream` falls back to `invoke`. Both
layers are things an application calls directly, so both are intercepted, and without this one
`embed_query` records TWICE. Picking a single layer per library instead would mean knowing every
library's internal delegation and re-checking it on every release.

The marker lives in a `ContextVar`, not a `threading.local`. Every task on an event loop shares one
thread, so a thread-local made the second call of an `asyncio.gather` look nested inside the first
and it was never recorded. A context is per task, is inherited by the tasks a call starts, and is
carried across `asyncio.to_thread`, which are exactly the boundaries "nested" has to follow.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar


class _Frame:
    """One intercepted call in progress. `open` goes False when it returns.

    A task started during the call inherits the context and can outlive it; what it asks after the
    call has returned is not part of that call."""

    def __init__(self, owner: object) -> None:
        self.owner = owner
        self.open = True


_FRAMES: ContextVar[tuple[_Frame, ...]] = ContextVar("llmtivo_frames", default=())


def is_nested(owner: object) -> bool:
    """Whether `owner` is already serving a call that this one is part of."""
    return any(frame.owner is owner and frame.open for frame in _FRAMES.get())


@contextmanager
def serving(owner: object) -> Iterator[None]:
    """Mark everything called inside the block as part of one call to `owner`.

    Never hold this across a `yield` to a consumer: a generator shares its consumer's context, so
    the consumer's own calls would be mistaken for nested ones.
    """
    frame = _Frame(owner)
    token = _FRAMES.set((*_FRAMES.get(), frame))
    try:
        yield
    finally:
        frame.open = False
        _FRAMES.reset(token)
