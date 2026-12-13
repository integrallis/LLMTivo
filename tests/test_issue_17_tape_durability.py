"""A recording that did not finish must never cost you the tape you already had."""

from __future__ import annotations

import random

import pytest

from llmtivo import Cassette, FileStore, Mode, Recorder

pytest_plugins = ["pytester"]

TEST = """
import os
from pathlib import Path

class Notes:
    def read(self, path): return Path(path).read_text()

def test_one(llmtivo):
    with llmtivo.patch(Notes, "read"):
        for name in os.environ["READ"].split():
            Notes().read(name)
        if os.environ.get("INTERRUPT"):
            raise KeyboardInterrupt
    assert not os.environ.get("FAIL")
"""


def _tapes(pytester) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in pytester.path.glob("tests/cassettes/*.jsonl.zst")}


@pytest.mark.parametrize("mode", ["record", "replay-or-record"])
def test_a_failing_run_keeps_the_previous_tape(pytester, monkeypatch, mode):
    pytester.makepyfile(test_m=TEST)
    pytester.maketxtfile(a="1", b="2", c="3")
    monkeypatch.setenv("READ", "a.txt b.txt")
    pytester.runpytest("-q", "--llmtivo=record").assert_outcomes(passed=1)
    before = _tapes(pytester)
    assert before

    monkeypatch.setenv("READ", "a.txt b.txt c.txt")
    monkeypatch.setenv("FAIL", "1")
    pytester.runpytest("-q", f"--llmtivo={mode}").assert_outcomes(failed=1)
    assert _tapes(pytester) == before


def test_an_interrupted_recording_leaves_no_tape(pytester, monkeypatch):
    pytester.makepyfile(test_m=TEST)
    pytester.maketxtfile(a="1", b="2", c="3")
    monkeypatch.setenv("READ", "a.txt")
    monkeypatch.setenv("INTERRUPT", "1")
    pytester.runpytest_subprocess("-q", "--llmtivo=record-new")
    assert _tapes(pytester) == {}


def test_a_torn_last_write_keeps_the_earlier_interactions(tmp_path):
    noise = random.Random(0)  # incompressible, so the last frame spans several zstd blocks
    recorder = Recorder(FileStore(tmp_path), "t", mode=Mode.RECORD)
    for prompt in "ABC":
        recorder.call({"model": "m", "messages": prompt}, lambda: noise.randbytes(400_000).hex())
    tape = tmp_path / "t.jsonl.zst"
    tape.write_bytes(tape.read_bytes()[:-60])
    assert len(Cassette(FileStore(tmp_path), "t").load()) == 2
