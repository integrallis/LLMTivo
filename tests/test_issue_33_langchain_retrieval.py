"""#33: retrievers, rerankers and text-completion models are on the tape too."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.language_models import BaseLLM
from langchain_core.outputs import Generation, GenerationChunk, LLMResult
from langchain_core.retrievers import BaseRetriever
from langchain_core.tools import create_retriever_tool
from pydantic import Field

from llmtivo import CassetteMiss, FingerprintDrift, MemoryStore, Mode, Recorder
from llmtivo.langchain import patched_langchain


def words(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower()))


class FolderRetriever(BaseRetriever):
    """Searches text files, as they are when asked."""

    folder: Path
    search_kwargs: dict[str, Any] = Field(default_factory=dict)

    def _get_relevant_documents(self, query: str, *, run_manager: Any) -> list[Document]:
        found = [(p.name, p.read_text()) for p in sorted(self.folder.glob("*.txt"))]
        return [
            Document(page_content=text, metadata={"file": name})
            for name, text in found
            if words(query) & words(text)
        ]


class OverlapReranker(BaseDocumentCompressor):
    """Puts the documents sharing most words with the query first."""

    def compress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Any = None
    ) -> Sequence[Document]:
        return sorted(documents, key=lambda d: -len(words(query) & words(d.page_content)))


class FolderLLM(BaseLLM):
    """Completes a prompt with the rest of the line it starts, from a folder of text."""

    folder: Path

    @property
    def _llm_type(self) -> str:
        return "folder"

    def _complete(self, prompt: str) -> str:
        for path in sorted(self.folder.glob("*.txt")):
            for line in path.read_text().splitlines():
                if line.startswith(prompt):
                    return line.removeprefix(prompt)
        raise ValueError(f"nothing starts with {prompt!r}")

    def _generate(self, prompts: list[str], *_args: Any, **_kwargs: Any) -> LLMResult:
        return LLMResult(generations=[[Generation(text=self._complete(p))] for p in prompts])

    def _stream(
        self, prompt: str, stop: Any = None, run_manager: Any = None, **_kw: Any
    ) -> Iterator:
        for word in self._complete(prompt).split():
            chunk = GenerationChunk(text=word)
            if run_manager:
                run_manager.on_llm_new_token(word, chunk=chunk)
            yield chunk


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "a.txt").write_text("The cat sat on the mat")
    (tmp_path / "b.txt").write_text("The dog ate the cat food")
    return tmp_path


def twice(folder: Path, app: Any, **options: Any) -> tuple[Any, Any, Recorder]:
    """What `app` gives live, and replayed after every file it read is gone."""
    store, results = MemoryStore(), []
    for mode in (Mode.RECORD, Mode.REPLAY):
        recorder = Recorder(store, "t", mode=mode)
        with patched_langchain(recorder, **options):
            results.append(app())
        for path in folder.glob("*.txt"):
            path.unlink()
    assert recorder.unplayed == 0
    return results[0], results[1], recorder


@pytest.mark.parametrize("ask", ["invoke", "ainvoke"])
def test_a_retriever_replays_its_documents(folder, ask):
    def app() -> list[Document]:
        found = getattr(FolderRetriever(folder=folder), ask)("cat food")
        return asyncio.run(found) if ask == "ainvoke" else found

    live, replayed, recorder = twice(folder, app)
    assert [d.metadata["file"] for d in live] == ["a.txt", "b.txt"]
    assert replayed == live
    assert all(type(d) is Document for d in replayed)
    assert recorder.stats.total == 1


def test_searching_differently_is_a_different_question(folder):
    store = MemoryStore()
    with patched_langchain(Recorder(store, "t", mode=Mode.RECORD)):
        FolderRetriever(folder=folder, search_kwargs={"k": 1}).invoke("cat")
    replay = Recorder(store, "t", mode=Mode.REPLAY)
    with (
        patched_langchain(replay),
        pytest.raises(FingerprintDrift, match=r"search_kwargs\.k: 1 → 2"),
    ):
        FolderRetriever(folder=folder, search_kwargs={"k": 2}).invoke("cat")


def test_a_retriever_used_as_a_tool_is_recorded_once(folder):
    def app() -> str:
        search = create_retriever_tool(FolderRetriever(folder=folder), "search", "Find notes.")
        return search.invoke({"query": "dog"})

    live, replayed, recorder = twice(folder, app)
    assert "dog ate" in live
    assert replayed == live
    assert recorder.stats.total == 1


@pytest.mark.parametrize("ask", ["compress_documents", "acompress_documents"])
def test_a_reranker_is_recorded(folder, ask):
    documents = [Document("a cat", id="1"), Document("a cat and a dog", metadata={"n": 1})]

    def app() -> list[Document]:
        ranked = getattr(OverlapReranker(), ask)(documents, "dog and cat")
        return asyncio.run(ranked) if ask == "acompress_documents" else ranked

    live, replayed, recorder = twice(folder, app)
    assert live == documents[::-1]
    assert replayed == live
    assert recorder.stats.total == 1


def test_a_reranker_defined_during_the_block_is_recorded():
    recorder = Recorder(MemoryStore(), "t", mode=Mode.RECORD)
    with patched_langchain(recorder):

        class Reversed(BaseDocumentCompressor):
            def compress_documents(self, documents: Any, query: str, callbacks: Any = None) -> Any:
                return documents[::-1]

        Reversed().compress_documents([Document("a")], "q")
    assert recorder.stats.recorded == 1
    assert "__init_subclass__" not in vars(BaseDocumentCompressor)


@pytest.mark.parametrize("named", [FolderRetriever, "FolderRetriever", "BaseRetriever"])
def test_a_local_retriever_is_left_alone(folder, named):
    recorder = Recorder(MemoryStore(), "t", mode=Mode.REPLAY)
    with patched_langchain(recorder, local_retrievers=[named]):
        assert len(FolderRetriever(folder=folder).invoke("cat")) == 2
        with pytest.raises(CassetteMiss):  # only what was named
            OverlapReranker().compress_documents([Document("a")], "q")
    assert recorder.stats.total == 0


class Heard(BaseCallbackHandler):
    def __init__(self) -> None:
        self.events: list[str] = []

    def on_llm_new_token(self, token: str, **_kwargs: Any) -> None:
        self.events.append(token)

    def on_llm_end(self, response: LLMResult, **_kwargs: Any) -> None:
        self.events.append(f"end: {response.generations[0][0].text}")

    def on_llm_error(self, error: BaseException, **_kwargs: Any) -> None:
        self.events.append(f"error: {error}")


async def gather(stream: Any) -> list[str]:
    return [piece async for piece in stream]


APPS = {
    "invoke": lambda llm, cfg: llm.invoke("The cat ", cfg),
    "ainvoke": lambda llm, cfg: asyncio.run(llm.ainvoke("The cat ", cfg)),
    "batch": lambda llm, cfg: llm.batch(["The cat ", "The dog "], cfg),
    "abatch": lambda llm, cfg: asyncio.run(llm.abatch(["The cat ", "The dog "], cfg)),
    "stream": lambda llm, cfg: list(llm.stream("The cat ", cfg)),
    "astream": lambda llm, cfg: asyncio.run(gather(llm.astream("The cat ", cfg))),
}


@pytest.mark.parametrize("how", APPS)
def test_a_text_model_replays_with_its_callbacks(folder, how):
    heard = []

    def app() -> Any:
        heard.append(Heard())
        return APPS[how](FolderLLM(folder=folder), {"callbacks": [heard[-1]]})

    live, replayed, recorder = twice(folder, app)
    assert replayed == live
    # sorted: LangChain announces the results of an `abatch` in whatever order they finish
    assert sorted(heard[0].events) == sorted(heard[1].events) != []
    assert recorder.stats.total == 1


def test_a_text_models_error_replays(folder):
    heard = []

    def app() -> str:
        heard.append(Heard())
        with pytest.raises(ValueError, match="nothing starts") as error:
            FolderLLM(folder=folder).invoke("A bird ", {"callbacks": [heard[-1]]})
        return str(error.value)

    live, replayed, _ = twice(folder, app)
    assert replayed == live
    assert heard[0].events == heard[1].events != []


def test_a_batch_that_returns_its_errors_replays_them(folder):
    def app() -> list[Any]:
        return FolderLLM(folder=folder).batch(["A bird "], return_exceptions=True)

    live, replayed, _ = twice(folder, app)
    assert [type(e) for e in replayed] == [type(e) for e in live] == [ValueError]
    assert str(replayed[0]) == str(live[0])
