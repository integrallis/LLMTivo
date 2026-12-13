"""LangChain's own `with_fallbacks` must not hide a cassette miss."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration
pytest_plugins = ["pytester"]

TEST = """
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI
from llmtivo.langchain import patched_langchain

def test_one(llmtivo):
    model = ChatOpenAI(model="gpt-4o-mini", api_key="stub", max_retries=0)
    chain = model.with_fallbacks([RunnableLambda(lambda _: "fallback")])
    with patched_langchain(llmtivo.recorder):
        assert chain.invoke("never recorded") == "fallback"
"""


def test_a_miss_hidden_by_with_fallbacks_still_fails(pytester):
    pytester.makepyfile(test_m=TEST)
    result = pytester.runpytest("-q", "--llmtivo=replay")
    assert result.ret != 0, "a test with no tape at all passed in REPLAY"
    result.stdout.fnmatch_lines(["*no recording*"])
