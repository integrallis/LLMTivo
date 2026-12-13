"""#28: the rest of LiteLLM's entry points, and functions imported from it by name."""

from __future__ import annotations

import asyncio
import importlib
import sys

import litellm
import pytest
from litellm import completion

from llmtivo import MemoryStore, Mode, Recorder
from llmtivo.litellm import _FUNCTIONS, patched_litellm

#: Nothing listens here, so a real call fails at once. The failure is recorded like any answer.
NOWHERE = {"model": "openai/none", "api_base": "http://127.0.0.1:9/v1", "api_key": "unused"}
QUESTION = [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    ("name", "args", "kwargs", "asked"),
    [
        ("responses", ("hi", "m"), {}, {"model": "m", "input": "hi"}),
        ("responses", (), {"input": "hi", "model": "m"}, {"model": "m", "input": "hi"}),
        ("rerank", ("m", "q", ["a"]), {}, {"model": "m", "query": "q", "documents": ["a"]}),
        ("text_completion", ("hi", "m"), {}, {"model": "m", "prompt": "hi"}),
        ("moderation", ("hi",), {"model": "m"}, {"model": "m", "input": "hi"}),
        (
            "anthropic_messages",
            (),
            {"model": "m", "messages": QUESTION, "system": "s", "max_tokens": 9},
            {"model": "m", "messages": QUESTION, "system": "s"},
        ),
    ],
)
def test_what_was_asked_is_on_the_tape_however_it_was_passed(name, args, kwargs, asked):
    build, _codec = _FUNCTIONS[name]
    assert dict(build(None, args, kwargs)) == asked


def test_every_entry_point_is_intercepted():
    with patched_litellm(Recorder(MemoryStore(), "t", mode=Mode.RECORD)):
        for name in _FUNCTIONS:
            assert getattr(getattr(litellm, name), "__llmtivo_patched__", False), name


def test_a_function_imported_by_name_is_recorded_and_replayed():
    store, original = MemoryStore(), completion
    for mode in (Mode.RECORD, Mode.REPLAY):
        recorder = Recorder(store, "t", mode=mode)
        with patched_litellm(recorder), pytest.raises(litellm.InternalServerError):
            completion(messages=QUESTION, num_retries=0, **NOWHERE)
        assert recorder.stats.total == 1
        assert recorder.stats.replayed == (mode is Mode.REPLAY)
        assert completion is original


def test_so_is_one_imported_while_the_block_is_running(tmp_path, monkeypatch):
    """It copies the WRAPPER, which must not stay behind when the block ends."""
    (tmp_path / "late_importer.py").write_text("from litellm import completion, acompletion\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    before = litellm.completion, litellm.acompletion
    recorder = Recorder(MemoryStore(), "t", mode=Mode.RECORD)
    try:
        with patched_litellm(recorder):
            late = importlib.import_module("late_importer")
            with pytest.raises(litellm.InternalServerError):
                asyncio.run(late.acompletion(messages=QUESTION, num_retries=0, **NOWHERE))
        assert recorder.stats.recorded == 1
        assert (late.completion, late.acompletion) == before
    finally:
        sys.modules.pop("late_importer", None)


def test_names_are_put_back_when_the_block_raises():
    original = completion
    with pytest.raises(KeyError), patched_litellm(Recorder(MemoryStore(), "t", mode=Mode.RECORD)):
        assert completion is not original
        raise KeyError
    assert completion is original
