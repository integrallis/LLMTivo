"""The LiteLLM seam — one integration that covers every provider LiteLLM covers.

The alternative, and the reason this module exists: write an adapter per provider. A comparable
project ships five (OpenAI, Anthropic, Gemini, Ollama, Groq) and gains a maintenance obligation with
each one — a new provider, or a changed SDK surface, is a code change. LiteLLM already normalises
that surface across 100+ providers, so patching **its** entry points buys the same coverage from a
single place, and a provider LiteLLM adds arrives for free.

    from llmtivo import Recorder, FileStore, Mode
    from llmtivo.litellm import patched_litellm

    with patched_litellm(Recorder(FileStore("tests/cassettes"), test_id, mode=Mode.REPLAY)):
        run_the_thing_under_test()

Both the sync and async entry points are covered, along with LangChain's `ChatLiteLLM` when it is
installed — an application built on LangChain never calls `litellm.completion` directly, so patching
only the former would silently record nothing.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from typing import Any

from llmtivo.codec import AUTO, Codec
from llmtivo.intercept import RequestBuilder, first_of, patched, rebound
from llmtivo.keys import NOT_ASKED, DescribedRequest
from llmtivo.langchain import chat_targets
from llmtivo.recorder import Recorder  # noqa: TC001 - part of the public signatures

#: Marks which LiteLLM response class a recorded payload came from, so replay rebuilds the same one.
_TYPE_KEY = "__litellm_class__"


def _request(
    instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any], *names: str
) -> dict[str, Any]:
    """`names` are what the positional arguments are called, in order."""
    if instance is not None:  # `client.invoke(messages)`: no model among them
        names = tuple(name for name in names if name != "model")
    given = dict(zip(names, args, strict=False)) | kwargs
    model = given.pop("model", None) or first_of(instance, "model", "model_name")
    request = DescribedRequest(model=str(model))
    request.update({k: v for k, v in given.items() if v is not None and k not in NOT_ASKED})
    request.legacy = _legacy(instance, args, kwargs)
    return request


def _legacy(instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """The call as 0.1 described it, mistakes included: an embedding's input is missing, and a
    positional model is taken for the messages. Only ever compared with tapes made that way."""
    model = kwargs.get("model") or first_of(instance, "model", "model_name")
    messages = kwargs.get("messages")
    if messages is None and args:
        messages = args[0]
    request = {"model": str(model), "messages": messages, "tools": kwargs.get("tools")}
    return {k: v for k, v in request.items() if v is not None}


def litellm_request(instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """The request dict for a LiteLLM call.

    LiteLLM's `completion(model=..., messages=[...])` is keyword-driven, so unlike a chat-client
    method the model is in the CALL rather than on the instance. Falls back to the instance for
    `ChatLiteLLM`, where it is an attribute. Everything else that is part of the question goes in
    too; sampling and transport do not.
    """
    return _request(instance, args, kwargs, "model", "messages")


def litellm_embedding_request(
    instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    """The request dict for `embedding(model=..., input=[...])`. The input IS the question."""
    return _request(instance, args, kwargs, "model", "input")


def _called_with(*names: str) -> RequestBuilder:
    """Describes a call to a function whose first parameters are `names`."""
    return lambda instance, args, kwargs: _request(instance, args, kwargs, *names)


def _encode(response: Any) -> Any:
    """A LiteLLM response as a plain dict, tagged with the class to rebuild it as."""
    import litellm

    name = type(response).__name__
    if getattr(litellm, name, None) is not type(response) or not hasattr(response, "model_dump"):
        return AUTO.encode(response)
    return {**AUTO.encode(response.model_dump()), _TYPE_KEY: name}


def _decode(payload: Any) -> Any:
    """The inverse of [_encode][llmtivo.litellm._encode].

    Without this a replayed response is whatever `json.dumps(default=str)` made of a `ModelResponse`
    — a STRING — and the caller's very next line, `response["choices"][0]["message"]["content"]`,
    raises `TypeError: string indices must be integers`. A replayed response has to be the same TYPE
    the live call returned.
    """
    if not isinstance(payload, dict) or _TYPE_KEY not in payload:
        return AUTO.decode(payload)
    import litellm

    fields = AUTO.decode({k: v for k, v in payload.items() if k != _TYPE_KEY})
    cls = getattr(litellm, payload[_TYPE_KEY], None)
    return cls(**fields) if cls is not None else fields


#: Translates LiteLLM responses to and from the JSON on the tape.
RESPONSE_CODEC = Codec(_encode, _decode)

#: The module's entry points: how to describe a call to each, and how to store what it returns.
#:
#: Absent on purpose: images, speech and transcription, whose answers are files.
_FUNCTIONS: dict[str, tuple[RequestBuilder, Codec]] = {
    "completion": (litellm_request, RESPONSE_CODEC),
    "acompletion": (litellm_request, RESPONSE_CODEC),
    "embedding": (litellm_embedding_request, RESPONSE_CODEC),
    "aembedding": (litellm_embedding_request, RESPONSE_CODEC),
    "responses": (_called_with("input", "model"), AUTO),
    "aresponses": (_called_with("input", "model"), AUTO),
    "text_completion": (_called_with("prompt", "model"), AUTO),
    "atext_completion": (_called_with("prompt", "model"), AUTO),
    "rerank": (_called_with("model", "query", "documents"), AUTO),
    "arerank": (_called_with("model", "query", "documents"), AUTO),
    "moderation": (_called_with("input", "model"), AUTO),
    "amoderation": (_called_with("input", "model"), AUTO),
    "anthropic_messages": (_called_with("max_tokens", "messages", "model"), AUTO),
}


def _targets() -> list[tuple[Any, ...]]:
    """Every LiteLLM entry point present in this environment.

    Resolved at call time and tolerant of absence: LiteLLM is an OPTIONAL dependency, and a project
    using only `ChatLiteLLM` (or only the module functions) must not be forced to install the other.

    BOTH LAYERS, when both are installed. `ChatLiteLLM.invoke` calls `litellm.completion`
    underneath, and the inner call is recognised as part of the outer one (see [llmtivo.nesting]).
    Choosing only the higher layer meant that merely having `langchain_litellm` installed stopped
    direct `litellm.completion` calls from being recorded at all.
    """
    found: list[tuple[Any, ...]] = []
    with contextlib.suppress(ImportError):
        from langchain_litellm import ChatLiteLLM

        # already covered when `patched_langchain` is active: these are BaseChatModel's methods
        if not getattr(getattr(ChatLiteLLM, "invoke", None), "__llmtivo_patched__", False):
            found += [(*target, AUTO) for target in chat_targets(ChatLiteLLM)]

    with contextlib.suppress(ImportError):
        import litellm

        found += [
            (litellm, name, build, None, codec)
            for name, (build, codec) in _FUNCTIONS.items()
            if hasattr(litellm, name)
        ]
    return found


@contextlib.contextmanager
def patched_litellm(recorder: Recorder) -> Iterator[Recorder]:
    """Route every available LiteLLM entry point through `recorder`, on ONE tape.

    One tape, one ordinal sequence: a run that calls a chat model and an embedding model records
    them in the order they actually happened, which is what makes the tape an account of the run
    rather than a set of per-client fragments.

    Functions imported by name, as in `from litellm import completion`, are found in the modules
    that hold them. One kept anywhere else, such as a default argument or an attribute of an object,
    cannot be.

    Raises if LiteLLM is not installed at all — a silent no-op would look exactly like a test whose
    model calls were recorded, which is the failure this library exists to prevent.
    """
    targets = _targets()
    if not targets:
        raise RuntimeError(
            "neither litellm nor langchain_litellm is importable — install one, or use "
            "llmtivo.intercept.patched to name the client yourself"
        )

    originals = [(t, name, getattr(t, name)) for t, name, *_ in targets if not isinstance(t, type)]
    with contextlib.ExitStack() as stack:
        for target, method, build_request, seam, codec in targets:
            stack.enter_context(
                patched(
                    target,
                    method,
                    recorder,
                    build_request=build_request,
                    codec=codec,
                    **({} if seam is None else {"seam": seam}),
                    _finish=False,
                )
            )
        swaps = [(original, getattr(module, name)) for module, name, original in originals]
        stack.enter_context(rebound(swaps, outside="litellm"))
        yield recorder
        recorder.finish()
