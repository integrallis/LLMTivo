"""#33: a real RAG chain — embed, retrieve, rerank, generate — and real text-completion models."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import litellm
import pytest
from langchain_core.documents import BaseDocumentCompressor, Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_ollama import OllamaLLM
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from llmtivo import FileStore, Mode, Recorder
from llmtivo.cli import main
from llmtivo.guard import blocked_network
from llmtivo.langchain import patched_langchain

from .conftest import OLLAMA, OLLAMA_MODEL, RERANKER, requires, twice

LEGACY = Path(__file__).parent / "legacy"

FACTS = [
    "Cats are obligate carnivores, so they eat meat and fish.",
    "The stock market closed lower on Tuesday.",
    "Cows eat grass, hay and silage.",
]


class ServedReranker(BaseDocumentCompressor):
    """A reranker as an application writes one: over a model server."""

    model: str = "huggingface/cross-encoder/ms-marco-MiniLM-L6-v2"

    def compress_documents(
        self, documents: Sequence[Document], query: str, callbacks: Any = None
    ) -> Sequence[Document]:
        ranked = litellm.rerank(
            model=self.model,
            query=query,
            documents=[d.page_content for d in documents],
            api_base=RERANKER,
            api_key="unused",
            top_n=1,
        )
        return [
            documents[r["index"]].model_copy(update={"metadata": {"score": r["relevance_score"]}})
            for r in ranked.results
        ]


def kinds(recorder: Recorder) -> list[str]:
    """What each call on the tape was."""
    names = ("embedding", "retriever", "reranker", "model")
    return [next(n for n in names if n in item.request) for item in recorder.cassette.load()]


def rag(recorder: Recorder, **options: Any) -> tuple[list[Document], Sequence[Document], str]:
    question = "What do cats eat?"
    with patched_langchain(recorder, **options):
        index = InMemoryVectorStore(OpenAIEmbeddings(model="text-embedding-3-small"))
        index.add_texts(FACTS)
        found = index.as_retriever(search_kwargs={"k": 2}).invoke(question)
        best = ServedReranker().compress_documents(found, question)
        answer = ChatOpenAI(model="gpt-4o-mini").invoke(
            f"Answer in five words or fewer, from this: {best[0].page_content}\n{question}"
        )
    return found, best, str(answer.content)


@pytest.mark.local_server
def test_a_rag_chain_replays_with_its_documents_intact(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    live, replayed = twice(llmtivo, rag)
    found, best, answer = live
    assert best[0].page_content == FACTS[0]
    assert best[0].metadata["score"] > 0
    assert "meat" in answer.lower()
    assert replayed == live
    assert type(replayed[0][0]) is Document
    assert len(found) == 2

    asked = kinds(llmtivo.recorder)
    assert asked == ["embedding", "retriever", "reranker", "model"]


@pytest.mark.local_server
def test_a_local_retriever_runs_and_its_embeddings_are_taped(llmtivo, recording):
    if recording:
        requires("OPENAI_API_KEY")

    local = lambda recorder: rag(recorder, local_retrievers=["VectorStoreRetriever"])
    live, replayed = twice(llmtivo, local)
    assert [d.page_content for d in replayed[0]] == [d.page_content for d in live[0]]
    assert replayed[2] == live[2]
    asked = kinds(llmtivo.recorder)
    assert asked == ["embedding", "embedding", "reranker", "model"]


@pytest.mark.local_server
def test_a_text_completion_model_replays(llmtivo):
    def app(recorder: Recorder) -> tuple[str, list[str], list[str]]:
        with patched_langchain(recorder):
            model = OllamaLLM(model=OLLAMA_MODEL, base_url=OLLAMA, temperature=0, num_predict=8)
            prompt = "Complete this, code only: def add(a, b): return"
            return model.invoke(prompt), list(model.stream(prompt)), model.batch([prompt])

    live, replayed = twice(llmtivo, app)
    assert live[0]
    assert len(live[1]) > 1
    assert replayed == live


@pytest.mark.parametrize("migrated", [False, True])
def test_a_tape_from_before_retrievers_were_recorded_still_replays(migrated, tmp_path):
    """Recorded from OpenAI by llmtivo 0.1.7 itself, which saw only the embedding a retriever asks
    for. Never re-record it."""
    shutil.copy(LEGACY / "retriever-0.1.7.jsonl.zst", tmp_path)
    if migrated:
        assert main(["migrate", str(tmp_path)]) == 0
    recorder = Recorder(FileStore(tmp_path), "retriever-0.1.7", mode=Mode.REPLAY)
    with patched_langchain(recorder), blocked_network():
        index = InMemoryVectorStore(OpenAIEmbeddings(model="text-embedding-3-small"))
        index.add_texts(["Cats eat meat and fish.", "Cows eat grass."])
        [found] = index.as_retriever(search_kwargs={"k": 1}).invoke("What do cats eat?")
        answer = ChatOpenAI(model="gpt-4o-mini").invoke(
            f"Answer in three words, from this: {found.page_content}"
        )
    assert found.page_content == "Cats eat meat and fish."
    assert answer.content
    assert recorder.unplayed == 0
