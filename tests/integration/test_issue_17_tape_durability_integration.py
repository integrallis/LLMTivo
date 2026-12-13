"""Re-recording while the provider is down must not cost the committed tape."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration
pytest_plugins = ["pytester"]

TEST = """
from pathlib import Path
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from llmtivo.langchain import patched_langchain

@tool
def read(path: str) -> str:
    "Read a file."
    return Path(path).read_text()

def test_one(llmtivo):
    with patched_langchain(llmtivo.recorder):
        note = read.invoke({"path": "note.txt"})
        if note == "ask the model":
            # nothing listens on the discard port, so this is a real connection failure
            ChatOpenAI(
                model="gpt-4o-mini", api_key="x", base_url="http://127.0.0.1:9", max_retries=0
            ).invoke(note)
"""


def test_a_failed_re_record_keeps_the_previous_tape(pytester):
    pytester.makepyfile(test_m=TEST)
    pytester.maketxtfile(note="just a note")
    pytester.runpytest("-q", "--llmtivo=record").assert_outcomes(passed=1)
    (tape,) = pytester.path.glob("tests/cassettes/*.jsonl.zst")
    before = tape.read_bytes()

    pytester.maketxtfile(note="ask the model")
    pytester.runpytest("-q", "--llmtivo=record").assert_outcomes(failed=1)
    assert tape.exists(), "the failed re-record deleted the tape"
    assert tape.read_bytes() == before
