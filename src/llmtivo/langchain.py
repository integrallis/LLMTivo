"""The LangChain seam — one adapter covering LangChain, LangGraph and DeepAgents.

LangGraph and DeepAgents look like three integrations and are one. Neither has a model-call surface
of its own: a LangGraph node calls a chat model, and DeepAgents is a graph over LangGraph. Every
path bottoms out in `langchain_core.language_models.BaseChatModel`, and no provider package
overrides its public entry points — `ChatAnthropic` and `ChatOpenAI` implement `_generate`/`_stream`
and inherit `invoke`/`ainvoke`/`stream`/`astream` unchanged. So ONE patch on the base class records
every provider, every framework, and a provider package that does not exist yet.

    from llmtivo import Recorder, FileStore, Mode
    from llmtivo.langchain import patched_langchain

    with patched_langchain(Recorder(FileStore("tests/cassettes"), test_id, mode=Mode.REPLAY)):
        run_the_graph()

## Why this and not only the LiteLLM seam

[llmtivo.litellm][] covers applications that route through LiteLLM. Most LangChain applications do
not: `ChatAnthropic` talks to the `anthropic` SDK directly and never enters LiteLLM at all, so the
LiteLLM seam would record NOTHING and the silence would look exactly like a test with no model
calls. Which seam an application needs is a question about its imports, not its dependencies.

## Why a codec

A cassette is JSON, and `json.dumps(default=str)` turns an unrecognised object into its `repr`.
Without translation a replayed `AIMessage` arrives as a string and the application's next line —
`response.content`, `response.tool_calls` — raises `AttributeError`. A replayed response has to be
the same TYPE the live call returned, so messages are dumped to plain dicts on the way in and
rebuilt on the way out. See [llmtivo.codec].

Replaying a call, callbacks included, is [llmtivo.langchain_replay].
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterable, Iterator, Sequence
from typing import Any

from llmtivo.codec import AUTO
from llmtivo.intercept import RequestBuilder, Seam, first_of, patched, patched_all
from llmtivo.keys import NOT_ASKED, DescribedRequest
from llmtivo.langchain_replay import ChatSeam, ChatStreamSeam, TextSeam, TextStreamSeam
from llmtivo.recorder import Recorder  # noqa: TC001 - part of the public signatures

#: The tool entry points, both defined on `BaseTool`. `run`/`arun` are deliberately absent:
#: `BaseTool.invoke` calls `self.run(...)`, so intercepting both layers would record every tool call
#: twice. `StructuredTool` overrides `ainvoke` but delegates down to the base, so the base seam
#: still catches async tools.
_TOOL_METHODS = ("invoke", "ainvoke")

#: The embedding entry points. All four are OVERRIDDEN by concrete classes — unlike `BaseChatModel`,
#: whose subclasses inherit `invoke` — so the base class is not the seam and each implementation has
#: to be patched. `embed_query` delegates to `embed_documents` in the common implementation, which is
#: why interception is re-entrancy-guarded rather than restricted to one layer.
_EMBEDDING_METHODS = ("embed_documents", "embed_query", "aembed_documents", "aembed_query")

#: The reranker entry points, overridden by each implementation like the embedding ones.
_RERANKER_METHODS = ("compress_documents", "acompress_documents")

#: The retriever entry points. Implementations supply `_get_relevant_documents` underneath.
_RETRIEVER_METHODS = ("invoke", "ainvoke")

#: Text-completion models. `batch` is here, unlike a chat model's: it sends all its prompts in one
#: request instead of going through `invoke`.
_LLM_METHODS: dict[str, type[Seam]] = {
    "invoke": TextSeam,
    "ainvoke": TextSeam,
    "batch": TextSeam,
    "abatch": TextSeam,
    "stream": TextStreamSeam,
    "astream": TextStreamSeam,
}

#: Translates LangChain messages to and from the JSON on the tape.
MESSAGE_CODEC = AUTO


#: Keyword arguments that are either read separately or no part of the question.
_NOT_STORED = NOT_ASKED | {"input", "config", "model"}


def langchain_request(
    instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    """The request dict for a chat-model call.

    A LangChain chat model keeps its model name on the INSTANCE (`ChatAnthropic(model=...)`), unless
    the call overrides it, and takes the input as the first positional argument, which may be a
    string, a message list, or a `PromptValue`. A `PromptValue` is unpacked: its repr includes
    message ids, which LangGraph makes fresh on every run.
    """
    model = first_of(instance, "model", "model_name", "_llm_type")
    request = DescribedRequest(model=str(kwargs.get("model") or model))
    request.legacy = {"model": model}
    prompt = args[0] if args else kwargs.get("input")
    if prompt is not None:
        to_messages = getattr(prompt, "to_messages", None)
        request["messages"] = to_messages() if callable(to_messages) else prompt
        request.legacy["messages"] = prompt
    request.update({k: v for k, v in kwargs.items() if k == "stop" or k not in _NOT_STORED})
    if "tools" in kwargs:
        request.legacy["tools"] = kwargs["tools"]
    return request


#: Parameters the FRAMEWORK injects, which are never part of what was asked. A tool that declares
#: one (deepagents' file tools take a `ToolRuntime`) gets it delivered alongside the model's own
#: arguments — and a `ToolRuntime` reprs the whole message state, message IDs included, which are
#: fresh UUIDs every run. Fingerprinting them made such a tool drift from ITSELF between two
#: identical runs: measured on a whole-build tape where every `read_file` call drifted and a
#: 14-minute recording could not be replayed once.
_INJECTED = ("runtime", "config", "callbacks", "run_manager", "state", "store", "tool_call_id")


def _asked(payload: Any) -> Any:
    """The arguments the MODEL chose, with the framework's delivery mechanism dropped."""
    if not isinstance(payload, dict):
        return payload
    return {k: v for k, v in payload.items() if k not in _INJECTED}


def tool_request(instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """The request dict for a TOOL execution.

    A tool call is addressed by the tool's NAME and the arguments it was given, both of which go
    into the fingerprint: different arguments are a different question, and the recorded answer must
    not be served for them. Framework-injected context (see `_INJECTED`) is how the call is
    DELIVERED, not what was asked, and is excluded.
    """
    request: dict[str, Any] = {"tool": str(getattr(instance, "name", "") or "")}
    if args:
        payload = args[0]
        # LangGraph hands a tool either its argument mapping or the whole ToolCall; the arguments
        # are what identifies the call either way
        if isinstance(payload, dict) and "args" in payload and "name" in payload:
            payload = payload["args"]
        request["args"] = _asked(payload)
    if kwargs:
        scrubbed = _asked(kwargs)
        if scrubbed:
            request["kwargs"] = scrubbed
    return request


def embedding_request(
    instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    """The request dict for an EMBEDDING call.

    Embeddings are model calls that are not chat models, so a chat-model seam misses them entirely
    and a replayed RAG pipeline keeps calling out — billed, non-deterministic, and silent, because
    the chat calls all replay and only the retrieval reaches the network.
    """
    texts = kwargs.get("texts") or kwargs.get("text")
    if texts is None and args:
        texts = args[0]
    model = getattr(instance, "model", None) or getattr(instance, "model_name", None) or ""
    return {
        "embedding": True,
        "model": str(model),
        "texts": [texts] if isinstance(texts, str) else list(texts or []),
    }


def llm_batch_request(
    instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    """The request dict for `BaseLLM.batch`, which sends its prompts as ONE call."""
    prompts = args[0] if args else kwargs.get("inputs") or []
    rest = {k: v for k, v in kwargs.items() if k not in ("inputs", "return_exceptions")}
    request = langchain_request(instance, (), rest)
    request["batch"] = [p.to_string() if hasattr(p, "to_string") else p for p in prompts]
    return request


def retriever_request(
    instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    """The request dict for a retriever: which one, how it searches, and what for."""
    given = {k: v for k, v in kwargs.items() if k not in ("input", "config") and k not in NOT_ASKED}
    return {
        "retriever": type(instance).__name__,
        "query": args[0] if args else kwargs.get("input"),
        "search_type": getattr(instance, "search_type", None),
        "search_kwargs": getattr(instance, "search_kwargs", None),
        **given,
    }


def reranker_request(
    instance: Any, args: tuple[Any, ...], kwargs: dict[str, Any]
) -> dict[str, Any]:
    """The request dict for a reranker. A document's id is left out: an in-memory index makes new
    ones every run."""
    given = dict(zip(("documents", "query"), args, strict=False)) | kwargs
    return {
        "reranker": type(instance).__name__,
        "model": first_of(instance, "model", "model_name"),
        "query": given.get("query"),
        "documents": [
            {"page_content": d.page_content, "metadata": d.metadata}
            for d in given.get("documents") or []
        ],
    }


class _LocalSeam(Seam):
    """Leaves alone the retrievers and rerankers the caller says are cheap and deterministic.

    And all of them, for a tape made before they were recorded. It holds the calls made underneath,
    which still have to find their recordings."""

    def __init__(self, local: Iterable[type | str], recorder: Recorder) -> None:
        local = list(local)
        self._recorder = recorder
        self._names = {item for item in local if isinstance(item, str)}
        self._classes = tuple(item for item in local if isinstance(item, type))

    def ignores(self, instance: Any) -> bool:
        """Whether this one was named, by its class or a base of it."""
        if self._recorder.predates_retrievers:
            return True
        named = {cls.__name__ for cls in type(instance).__mro__}
        return isinstance(instance, self._classes) or not self._names.isdisjoint(named)


def _subclasses(root: type) -> Iterator[type]:
    """Every loaded implementation under `root`, depth-first."""
    for sub in root.__subclasses__():
        yield sub
        yield from _subclasses(sub)


@contextlib.contextmanager
def _patched_overrides(
    base: type,
    methods: Sequence[str],
    recorder: Recorder,
    build_request: RequestBuilder,
    seam: Seam,
) -> Iterator[None]:
    """Intercept methods that every implementation of `base` OVERRIDES, ones imported later included.

    Unlike `BaseChatModel.invoke`, which is inherited, so the abstract base is not the seam and each
    implementation has to be patched.

    Walking `__subclasses__()` alone is not enough. Providers are imported lazily on purpose
    (`from langchain_openai import OpenAIEmbeddings` inside the function that embeds, so importing
    the module needs no key), which means the class does not exist when the patch goes in: the walk
    finds nothing and every embedding reaches the network while the chat calls all replay. So
    subclass CREATION is hooked for the duration too, and a class defined during the block is
    patched as it appears.
    """
    previous = base.__dict__.get("__init_subclass__")

    with contextlib.ExitStack() as stack:

        def intercept(cls: type) -> None:
            for name in methods:
                attr = cls.__dict__.get(name)
                if attr is not None and not getattr(attr, "__llmtivo_patched__", False):
                    stack.enter_context(
                        patched(
                            cls,
                            name,
                            recorder,
                            build_request=build_request,
                            codec=MESSAGE_CODEC,
                            seam=seam,
                            _finish=False,
                        )
                    )

        def on_new_subclass(cls: type, /, **kwargs: Any) -> None:
            if previous is not None:
                previous.__func__(cls, **kwargs)
            else:
                super(base, cls).__init_subclass__(**kwargs)  # type: ignore[arg-type]
            intercept(cls)

        for cls in [base, *_subclasses(base)]:
            intercept(cls)
        # setattr, not assignment: `__init_subclass__` is an implicit classmethod slot and a direct
        # assignment is not expressible in the type system
        setattr(base, "__init_subclass__", classmethod(on_new_subclass))  # noqa: B010
        try:
            yield
        finally:
            if previous is not None:
                setattr(base, "__init_subclass__", previous)  # noqa: B010
            else:
                delattr(base, "__init_subclass__")


#: The public entry points, all four defined on `BaseChatModel` itself. `batch` is deliberately
#: absent: it is implemented in terms of `invoke`, so patching it too would record every batched
#: call twice.
_METHODS: dict[str, type[Seam]] = {
    "invoke": ChatSeam,
    "ainvoke": ChatSeam,
    "stream": ChatStreamSeam,
    "astream": ChatStreamSeam,
}


def chat_targets(cls: Any) -> list[tuple[Any, ...]]:
    """The chat entry points of `cls`, each with how to describe, capture and replay it."""
    return [
        (cls, name, langchain_request, seam())
        for name, seam in _METHODS.items()
        if hasattr(cls, name)
    ]


def _other_targets(retrievers: Seam) -> Iterator[tuple[Any, ...]]:
    """What else LangChain runs that is paid for or can change: tools, retrievers, text models.

    Each is optional, so that an old or partial `langchain_core` still has its chat models covered.
    """
    # Tool EXECUTIONS go on the same tape. The model saying "call search" is recorded as `tool_calls`
    # on the message, but the framework then actually RUNS that tool, and that is not a model call —
    # it never reaches the chat-model seam. A tool that hits an API is billed and non-deterministic
    # on every replay, and its result feeds the next prompt, so a drifting tool invalidates the tape
    # of a model that behaved identically. One ordinal sequence keeps model and tool in real order.
    with contextlib.suppress(ImportError):
        from langchain_core.tools import BaseTool

        for name in _TOOL_METHODS:
            yield BaseTool, name, tool_request
    # A live index can return other documents than it did, and those are the next prompt. A
    # retriever used AS a tool is part of that tool's call, so it is on the tape once.
    with contextlib.suppress(ImportError):
        from langchain_core.retrievers import BaseRetriever

        for name in _RETRIEVER_METHODS:
            yield BaseRetriever, name, retriever_request, retrievers
    with contextlib.suppress(ImportError):
        from langchain_core.language_models import BaseLLM

        for name, seam in _LLM_METHODS.items():
            build = llm_batch_request if name.endswith("batch") else langchain_request
            yield BaseLLM, name, build, seam()


@contextlib.contextmanager
def _patched_implementations(recorder: Recorder, rerankers: Seam) -> Iterator[None]:
    """Intercept embeddings and rerankers, whose implementations override the public methods."""
    with contextlib.ExitStack() as stack:
        with contextlib.suppress(ImportError):
            from langchain_core.embeddings import Embeddings

            stack.enter_context(
                _patched_overrides(
                    Embeddings, _EMBEDDING_METHODS, recorder, embedding_request, Seam()
                )
            )
        with contextlib.suppress(ImportError):
            from langchain_core.documents import BaseDocumentCompressor

            stack.enter_context(
                _patched_overrides(
                    BaseDocumentCompressor, _RERANKER_METHODS, recorder, reranker_request, rerankers
                )
            )
        yield


@contextlib.contextmanager
def patched_langchain(
    recorder: Recorder,
    *,
    local_tools: Iterable[str] = (),
    local_retrievers: Iterable[type | str] = (),
) -> Iterator[Recorder]:
    """Route every LangChain model, tool, retriever and reranker call through `recorder`, on ONE
    tape.

    Patches `BaseChatModel` itself, so a model constructed INSIDE the code under test is covered
    too — which is the normal case for a graph that builds its own nodes, and something a per-
    instance wrapper cannot reach.

    Raises if `langchain_core` is not installed: a silent no-op would look exactly like a test whose
    model calls were recorded, which is the failure this library exists to prevent.
    """
    try:
        from langchain_core.language_models import BaseChatModel
    except ImportError as exc:  # pragma: no cover - exercised by the import-failure test
        raise RuntimeError(
            "langchain_core is not importable — install llmtivo[langchain], or use "
            "llmtivo.intercept.patched to name the client yourself"
        ) from exc

    # Tools whose EFFECT is the point run on replay instead of being served. A recorded
    # "Updated file …" is a string, not a file: taping a local write left the sandbox empty, the
    # pass that asks the disk fired a nudge that exists in no recording, and the tape could never
    # replay. Network tools stay taped — that is what the tape is for.
    recorder.local_tools = set(local_tools)

    # A local index is cheap and gives the same answer every time, so it can stay out of this
    # altogether. The embeddings it asks for are still recorded, in their own right.
    local = _LocalSeam(local_retrievers, recorder)
    targets = [*chat_targets(BaseChatModel), *_other_targets(local)]
    with (
        _patched_implementations(recorder, local),
        patched_all(targets, recorder, build_request=langchain_request, codec=MESSAGE_CODEC),
    ):
        yield recorder
