"""#44 on answers real providers gave, through each seam. Reads the committed tapes only."""

from __future__ import annotations

from pathlib import Path

import pytest

from llmtivo.cli import _tapes
from llmtivo.served import releases

DATED = "gpt-4o-mini-2024-07-18"


@pytest.fixture(scope="module")
def named() -> dict[tuple[str, str, bool], set[str]]:
    """(module, requested model, streamed) -> the releases named."""
    found: dict[tuple[str, str, bool], set[str]] = {}
    for tape in _tapes(Path(__file__).parent / "cassettes"):
        module = tape.name.split(".py_")[0].removeprefix("tests_integration_test_")
        for item in tape.load():
            for model, names in releases([item]).items():
                key = (module, model, bool(item.meta.get("stream")))
                found.setdefault(key, set()).update(names)
    return found


@pytest.mark.parametrize(
    ("module", "requested", "streamed", "release"),
    [
        ("langchain_live", "gpt-4o-mini", False, DATED),
        ("issue_03_stream_guard", "gpt-4o-mini", True, DATED),  # LangChain, streamed
        ("http_seam", "gpt-4o-mini", False, DATED),
        ("http_seam", "gpt-4o-mini", True, DATED),
        ("http_seam", "gemini-2.5-flash", False, "gemini-3.5-flash-lite"),
        ("http_seam", "gemini-2.5-flash", True, "gemini-3.5-flash-lite"),
        ("litellm", "openai/gpt-4o-mini", False, DATED),
        ("litellm", "openai/gpt-4o-mini", True, DATED),
    ],
)
def test_each_seam_records_the_release(named, module, requested, streamed, release):
    found = {
        name
        for (where, model, stream), names in named.items()
        if module in where and model == requested and stream is streamed
        for name in names
    }
    assert release in found
