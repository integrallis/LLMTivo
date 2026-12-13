"""The interception seam — putting a [Recorder][llmtivo.recorder.Recorder] in front of a real client.

`Recorder.call` is the whole state machine and it takes a `perform` callable, so recording something
means routing that client's call through it. This module does that by PATCHING a method on a class
for the duration of a test, and restoring it afterwards.

## Why patching, and why it is narrow

The alternative — asking every call site to route through LLMTivo — does not work on code you did not
write, and it is exactly the "flag in the production path" hazard: a seam the application knows
about is a seam that can be switched on in production. Patching keeps LLMTivo entirely inside the
test process. The application under test contains no LLMTivo code and cannot accidentally ship it.

The patch is deliberately narrow:

  * **One method on one class at a time.** No import hooks, no HTTP-layer monkeying, no global
    transport swap — those catch calls you did not mean to record and break in surprising ways.
  * **Restored unconditionally and exactly**, even when the test raises, so a failure never leaks a
    patched class into the next test.
  * **Re-entrant-safe.** Patching the same target twice is refused rather than silently nesting,
    because an accidental double-patch would record every call twice.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from types import ModuleType
from typing import Any

from llmtivo.codec import AUTO, Codec
from llmtivo.keys import is_runnable_config
from llmtivo.nesting import is_nested
from llmtivo.recorder import Outcome, Recorder  # noqa: TC001 - part of the public signatures

#: How a call's arguments become the request dict that gets fingerprinted and recorded.
#: The default handles the common `invoke(messages, **kwargs)` shape.
RequestBuilder = Callable[[Any, tuple[Any, ...], dict[str, Any]], dict[str, Any]]

_ABSENT = object()


class Seam:
    """What a framework adds around a call, beyond the call itself. The default adds nothing."""

    def before(
        self, args: tuple[Any, ...], kwargs: dict[str, Any], notes: dict[str, Any]
    ) -> tuple[tuple[Any, ...], dict[str, Any]]:
        """The arguments to perform a LIVE call with. Anything put in `notes` goes on the tape."""
        return args, kwargs

    def ignores(self, instance: Any) -> bool:
        """Whether calls on this object are left alone: neither recorded nor answered."""
        return False

    #: `replay(original, instance, args, kwargs, outcome)` gives the caller its recorded answer.
    #: None means the decoded response is the whole answer.
    replay: Callable[[Any, Any, tuple[Any, ...], dict[str, Any], Outcome], Any] | None = None


_PLAIN = Seam()


def first_of(holder: Any, *names: str) -> str:
    """The first of these attributes that `holder` has a value for: clients disagree on what to
    call the model."""
    return str(next((v for name in names if (v := getattr(holder, name, None))), ""))


def default_request(instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """The request dict for a typical chat client call.

    Reads the model name off the client instance, since that is where every client of note keeps it,
    and takes the first positional argument as the messages.
    """
    # a classmethod's "instance" is the class, whose `model` would be a descriptor and not a name
    holder = None if isinstance(instance, type) else instance
    request: dict[str, Any] = {"model": first_of(holder, "model", "model_name", "_model")}
    if args:
        request["messages"] = args[0]
    if more := [a for a in args[1:] if not is_runnable_config(a) and a is not None]:
        request["positional"] = more
    request.update(kwargs)
    return request


@contextmanager
def patched(
    target: Any,
    method: str,
    recorder: Recorder,
    *,
    build_request: RequestBuilder = default_request,
    codec: Codec = AUTO,
    seam: Seam = _PLAIN,
    _finish: bool = True,
) -> Iterator[Recorder]:
    """Route `target.method` through `recorder` for the duration of the block.

        with patched(ChatAnthropic, "invoke", recorder):
            run_the_thing_under_test()

    The original is restored on the way out whatever happens, and `recorder.finish()` is called on a
    clean exit so a freshly recorded tape gets compacted.
    """
    declared = vars(target).get(method, _ABSENT)
    found = inspect.getattr_static(target, method, None)
    # A static or class method is a descriptor around a function. Wrapping what `getattr` returns
    # would bind a classmethod to THIS class for good, so the function underneath is wrapped and the
    # wrapper put back in the same kind of descriptor.
    descriptor = type(found) if isinstance(found, (staticmethod, classmethod)) else None
    original = getattr(target, method) if descriptor is None else found.__func__
    if getattr(original, "__llmtivo_patched__", False):
        raise RuntimeError(
            f"{target.__name__}.{method} is already intercepted — a double patch would record "
            f"every call twice"
        )

    # A CLASS attribute is a method and receives `self`; a MODULE attribute is a plain function and
    # does not. litellm.completion is the latter, so assuming a bound method drops its first
    # argument and fails with "missing 1 required positional argument".
    is_method = isinstance(target, type) and descriptor is not staticmethod
    wrapper = _wrap(original, recorder, build_request, codec, seam, is_method=is_method)
    setattr(target, method, wrapper if descriptor is None else descriptor(wrapper))
    try:
        yield recorder
        if _finish:  # patched_all finishes once, after ALL its targets are restored
            recorder.finish()  # clean exit only: never compact a half-recorded tape
    finally:
        if declared is _ABSENT:
            # it was INHERITED. Writing it back would pin this version onto the subclass, and a
            # later patch of the base class would silently no longer reach it
            delattr(target, method)
        else:
            setattr(target, method, declared)


def _wrap(
    original: Any,
    recorder: Recorder,
    build_request: RequestBuilder,
    codec: Codec,
    seam: Seam,
    *,
    is_method: bool,
) -> Any:
    """`original`, routed through `recorder`, as the same kind of callable it already was."""

    def passes(arguments: tuple[Any, ...]) -> bool:
        return is_nested(recorder) or (is_method and seam.ignores(arguments[0]))

    class Routed:
        """One call: its request, how to perform it, and how to answer it from tape."""

        def __init__(self, arguments: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
            instance, args = (arguments[0], arguments[1:]) if is_method else (None, arguments)
            self.bound = arguments[:1] if is_method else ()
            self.request = build_request(instance, args, kwargs)
            self.notes: dict[str, Any] = {}
            self.args, self.kwargs, self.instance = args, kwargs, instance

        def perform(self) -> Any:
            """Make the live call, with whatever the seam adds to it."""
            args, kwargs = seam.before(self.args, self.kwargs, self.notes)
            return original(*self.bound, *args, **kwargs)

        @property
        def via(self) -> Callable[[Outcome], Any] | None:
            """How the seam turns a recorded outcome into this caller's answer, if it has a say."""
            if seam.replay is None:
                return None
            return functools.partial(seam.replay, original, self.instance, self.args, self.kwargs)

    # An ASYNC target must be awaited before its value can be recorded. Wrapping one in the sync
    # path puts the coroutine OBJECT on the tape — it fails to serialise, and the call is never
    # awaited. SDKs hide theirs behind decorators, hence `unwrap`.
    #
    # A STREAMING entry point returns a generator, not a response. Routing one through `call` puts
    # a generator object on the tape and replays something that yields nothing — the same class of
    # mistake as recording an un-awaited coroutine. `BaseChatModel.stream`/`astream` are exactly
    # this, and LangGraph and DeepAgents stream by default. (A function that streams only when ASKED
    # to is recognised by the recorder, from what it returns.)
    #
    # In each, a call made from inside another intercepted call is part of that one and passes
    # straight through. See [llmtivo.nesting].
    wrapper: Any
    if inspect.isasyncgenfunction(original):

        async def async_gen_wrapper(*args: Any, **kwargs: Any) -> Any:
            if passes(args):
                source = original(*args, **kwargs)
            else:
                call = Routed(args, kwargs)
                source = recorder.astream(call.request, call.perform, codec=codec, via=call.via)
            try:
                async for chunk in source:
                    yield chunk
            finally:
                await source.aclose()

        wrapper = async_gen_wrapper
    elif inspect.isgeneratorfunction(original):

        def gen_wrapper(*args: Any, **kwargs: Any) -> Any:
            if passes(args):
                yield from original(*args, **kwargs)
                return
            call = Routed(args, kwargs)
            yield from recorder.stream(call.request, call.perform, codec=codec, via=call.via)

        wrapper = gen_wrapper
    elif inspect.iscoroutinefunction(inspect.unwrap(original)):

        async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
            if passes(args):
                return await original(*args, **kwargs)
            call = Routed(args, kwargs)
            return await recorder.acall(
                call.request, call.perform, codec=codec, via=call.via, notes=call.notes
            )

        wrapper = async_wrapper
    else:

        def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
            if passes(args):
                return original(*args, **kwargs)
            call = Routed(args, kwargs)
            return recorder.call(
                call.request, call.perform, codec=codec, via=call.via, notes=call.notes
            )

        wrapper = sync_wrapper

    wrapper.__llmtivo_patched__ = True
    wrapper.__wrapped__ = original
    wrapper.__name__ = getattr(original, "__name__", "call")
    wrapper.__doc__ = getattr(original, "__doc__", None)
    return wrapper


@contextmanager
def patched_all(
    targets: Sequence[tuple[Any, ...]],
    recorder: Recorder,
    *,
    build_request: RequestBuilder = default_request,
    codec: Codec = AUTO,
) -> Iterator[Recorder]:
    """Intercept several targets with ONE recorder, so their calls share a single ordinal sequence.

    A run that calls a chat model and an embedding model — or mixes blocking and awaited calls —
    records them in the order they actually happened, which is what makes the tape an account of the
    run rather than a set of per-client fragments.

    Delegates to [patched][llmtivo.intercept.patched] rather than repeating the wrapper. A second
    copy is how the async branch got missed here once already: `patched` learned to await and this
    did not, so a mixed run recorded a coroutine object.
    """
    with contextlib.ExitStack() as stack:
        for entry in targets:
            # a target may carry its OWN request builder as a third element: one tape can span
            # kinds of call whose arguments look nothing alike — a chat model takes messages, a
            # tool takes named arguments — and forcing one shape onto both records neither well.
            # A fourth element is its [Seam][llmtivo.intercept.Seam].
            target, method = entry[0], entry[1]
            builder = entry[2] if len(entry) > 2 else build_request
            seam = entry[3] if len(entry) > 3 else _PLAIN
            stack.enter_context(
                patched(
                    target,
                    method,
                    recorder,
                    build_request=builder,
                    codec=codec,
                    seam=seam,
                    _finish=False,
                )
            )
        yield recorder
        recorder.finish()


@contextmanager
def rebound(swaps: Sequence[tuple[Any, Any]], *, outside: str) -> Iterator[None]:
    """Replace each `(old, new)` wherever a module has imported it by name.

    `from litellm import completion` copies the function into the importing module, where patching
    `litellm.completion` does not reach. Modules of the package `outside` are left alone: they are
    the implementation. On the way out every copy is put back, including one taken DURING the block
    by a module first imported then."""

    def swap(pairs: Sequence[tuple[Any, Any]]) -> None:
        wanted = {id(old): new for old, new in pairs}
        for name, module in list(sys.modules.items()):
            if name.partition(".")[0] == outside or not isinstance(module, ModuleType):
                continue
            held = [(k, wanted[id(v)]) for k, v in list(vars(module).items()) if id(v) in wanted]
            for attribute, replacement in held:
                setattr(module, attribute, replacement)

    swap(swaps)
    try:
        yield
    finally:
        swap([(new, old) for old, new in swaps])
