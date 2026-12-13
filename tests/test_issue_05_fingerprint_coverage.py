"""Anything that changes the QUESTION must change the fingerprint."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from llmtivo import fingerprint

USER = [{"role": "user", "content": "hi"}]


def _tool_call(arguments: str) -> list[dict]:
    call = {"id": "c", "function": {"name": "rm", "arguments": arguments}}
    return [{"role": "assistant", "content": None, "tool_calls": [call]}]


def _output(text: str) -> list[dict]:
    return [{"type": "function_call_output", "call_id": "c", "output": text}]


def _gemini_tool(name: str) -> list[dict]:
    return [{"function_declarations": [{"name": name}]}]


@pytest.mark.parametrize(
    ("before", "after"),
    [
        pytest.param(
            {"messages": USER, "system": "A"},
            {"messages": USER, "system": "B"},
            id="anthropic-system",
        ),
        pytest.param(
            {"input": "hi", "instructions": "A"},
            {"input": "hi", "instructions": "B"},
            id="openai-instructions",
        ),
        pytest.param({"contents": "A"}, {"contents": "B"}, id="gemini-contents"),
        pytest.param(
            {"contents": "A", "config": {"system_instruction": "A"}},
            {"contents": "A", "config": {"system_instruction": "B"}},
            id="gemini-system-instruction",
        ),
        pytest.param({"input": _output("1")}, {"input": _output("2")}, id="openai-tool-output"),
        pytest.param(
            {"messages": _tool_call("1")}, {"messages": _tool_call("2")}, id="chat-tool-calls"
        ),
        pytest.param(
            {"messages": USER, "response_format": {"title": "A"}},
            {"messages": USER, "response_format": {"title": "B"}},
            id="response-format",
        ),
        pytest.param(
            {"messages": USER, "tools": _gemini_tool("a")},
            {"messages": USER, "tools": _gemini_tool("b")},
            id="gemini-tool-names",
        ),
    ],
)
def test_a_changed_question_changes_the_fingerprint(before, after):
    assert fingerprint({"model": "m", **before}) != fingerprint({"model": "m", **after})


def test_a_per_call_langchain_model_override_changes_the_request():
    ChatOpenAI = pytest.importorskip("langchain_openai").ChatOpenAI

    from llmtivo.langchain import langchain_request

    model = ChatOpenAI(model="gpt-4o-mini", api_key="never-used")
    default = langchain_request(model, ("hi",), {})
    override = langchain_request(model, ("hi",), {"model": "other"})
    assert fingerprint(default) != fingerprint(override)


class Answer(BaseModel):
    word: str


class LongerAnswer(BaseModel):
    word: str
    why: str


def test_a_schema_given_as_a_class_is_part_of_the_question():
    """`client.chat.completions.parse(response_format=Answer)`: the class itself, not an instance."""
    asked = [
        fingerprint({"model": "m", "messages": USER, "response_format": schema})
        for schema in (Answer, LongerAnswer)
    ]
    assert asked[0] != asked[1]
