"""Concurrent awaited calls must each be recorded."""

from __future__ import annotations

import asyncio

from notes import Notes

from llmtivo import Cassette, MemoryStore, Mode, Recorder, patched


def test_gathered_calls_are_all_recorded(tmp_path):
    notes = Notes(tmp_path, a="1", b="2", c="3", d="4", e="5")

    async def fan_out() -> list[str]:
        return await asyncio.gather(*[notes.aread(name) for name in "abcde"])

    store = MemoryStore()
    with patched(Notes, "aread", Recorder(store, "t", mode=Mode.RECORD)):
        assert asyncio.run(fan_out()) == ["1", "2", "3", "4", "5"]
    assert len(Cassette(store, "t")) == 5


def test_a_default_aembed_query_is_recorded_once():
    """The default implementation runs `embed_query` on another THREAD."""
    import hashlib

    from langchain_core.embeddings import Embeddings

    from llmtivo.langchain import patched_langchain

    class HashedWords(Embeddings):
        """The hashing trick: a real, if modest, bag-of-words embedding."""

        model = "hashed-words"

        def embed_query(self, text: str) -> list[float]:
            vector = [0.0] * 16
            for word in text.lower().split():
                vector[hashlib.sha256(word.encode()).digest()[0] % 16] += 1.0
            return vector

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [self.embed_query(text) for text in texts]

    store = MemoryStore()
    with patched_langchain(Recorder(store, "t", mode=Mode.RECORD)):
        assert sum(asyncio.run(HashedWords().aembed_query("two words"))) == 2.0
    assert len(Cassette(store, "t")) == 1
