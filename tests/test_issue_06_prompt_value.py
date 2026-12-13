"""A `PromptValue` is its messages, not its repr."""

from __future__ import annotations

import pytest
from langchain_core.messages import HumanMessage
from langchain_core.prompt_values import ChatPromptValue

from llmtivo import fingerprint
from llmtivo.langchain import langchain_request

ChatOpenAI = pytest.importorskip("langchain_openai").ChatOpenAI

MODEL = ChatOpenAI(model="gpt-4o-mini", api_key="never-used")


def _fingerprint(prompt) -> str:
    return fingerprint(langchain_request(MODEL, (prompt,), {}))


def _prompt(message_id: str) -> ChatPromptValue:
    return ChatPromptValue(messages=[HumanMessage("hi", id=message_id)])


def test_message_ids_do_not_change_the_question():
    assert _fingerprint(_prompt("1")) == _fingerprint(_prompt("2"))


def test_a_prompt_value_fingerprints_like_its_messages():
    assert _fingerprint(_prompt("1")) == _fingerprint([HumanMessage("hi")])
