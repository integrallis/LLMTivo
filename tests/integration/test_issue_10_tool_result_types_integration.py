"""A real retriever tool's `Document` artifacts must survive replay."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from llmtivo.langchain import patched_langchain

from .conftest import requires, twice

if TYPE_CHECKING:
    from llmtivo import Recorder

pytestmark = pytest.mark.integration


def test_retriever_tool_artifacts_replay_as_documents(llmtivo, recording):
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
    from langchain_core.tools import create_retriever_tool
    from langchain_openai import OpenAIEmbeddings

    if recording:
        requires("OPENAI_API_KEY")

    pages = [
        Document("Cats purr when content.", metadata={"page": 1}, id="cats"),
        Document("Bridges carry traffic.", metadata={"page": 2}, id="bridges"),
    ]

    class Nearest(BaseRetriever):
        """The page whose OpenAI embedding is closest to the query's."""

        def _get_relevant_documents(self, query: str, *, run_manager: Any) -> list[Document]:
            embeddings = OpenAIEmbeddings(model="text-embedding-3-small", dimensions=64)
            asked = embeddings.embed_query(query)
            vectors = embeddings.embed_documents([page.page_content for page in pages])
            scores = [sum(a * b for a, b in zip(asked, v, strict=True)) for v in vectors]
            return [pages[scores.index(max(scores))]]

    def app(recorder: Recorder) -> Any:
        with patched_langchain(recorder):
            search = create_retriever_tool(
                Nearest(),
                "search",
                "Search.",
                response_format="content_and_artifact",
            )
            call = {"name": "search", "args": {"query": "kittens"}, "id": "1", "type": "tool_call"}
            return search.invoke(call)

    live, replayed = twice(llmtivo, app)
    assert [d.metadata["page"] for d in live.artifact] == [1]
    assert [type(d) for d in replayed.artifact] == [Document]
    assert replayed.artifact == live.artifact
    assert replayed.content == live.content
