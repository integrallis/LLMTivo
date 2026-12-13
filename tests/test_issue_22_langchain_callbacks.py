"""Callbacks are part of a LangChain call, so a replayed call must fire them too."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.callbacks import BaseCallbackHandler

from llmtivo import Cassette, FileStore, Mode, Recorder
from llmtivo.langchain import patched_langchain

ChatOpenAI = pytest.importorskip("langchain_openai").ChatOpenAI

#: Recorded from OpenAI by the integration test this one shares a question with.
TAPES = FileStore(Path(__file__).parent / "integration" / "cassettes")
TEST_ID = (
    "tests/integration/test_issue_03_stream_guard_integration.py"
    "::test_a_stream_that_falls_back_to_invoke_is_recorded_once"
)


def test_on_llm_end_fires_on_replay():
    class Usage(BaseCallbackHandler):
        def __init__(self) -> None:
            self.tokens: list[int] = []

        def on_llm_end(self, response, **_kwargs) -> None:
            self.tokens.append(response.generations[0][0].message.usage_metadata["total_tokens"])

    (recorded,) = Cassette(TAPES, TEST_ID).load()
    usage = Usage()
    model = ChatOpenAI(model="gpt-4o-mini", api_key="never-used", disable_streaming=True)
    with patched_langchain(Recorder(TAPES, TEST_ID, mode=Mode.REPLAY)):
        list(model.stream(recorded.request["messages"], config={"callbacks": [usage]}))
    assert len(usage.tokens) == 1
    assert usage.tokens[0] > 0
