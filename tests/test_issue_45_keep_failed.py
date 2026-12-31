"""A failed test's recording can be kept, when asked for, and then says what it is."""

from __future__ import annotations

import json

import pytest

from llmtivo import Cassette, FileStore, MemoryStore, Mode, Recorder
from llmtivo.cli import main
from llmtivo.reporting import Report

pytest_plugins = ["pytester"]

TEST = """
import os
import pytest

@pytest.fixture
def cleanup():
    yield
    assert "teardown" not in os.environ["HOW"]

def test_one(llmtivo, cleanup):
    how = os.environ["HOW"]
    assert "early" not in how
    for n in range(2):
        llmtivo.call({"model": "m", "messages": f"q{n}"}, lambda: os.environ["SAYS"])
    if "stream" in how:
        next(llmtivo.recorder.stream({"model": "m", "messages": "s"}, lambda: iter("abc")))
    if "skip" in how:
        pytest.skip()
    if "interrupt" in how:
        raise KeyboardInterrupt
    assert "fail" not in how, "the model was wrong"
"""


@pytest.fixture
def run(pytester, monkeypatch):
    pytester.makepyfile(test_m=TEST)

    def run(how, *options, says="x", subprocess=False):
        monkeypatch.setenv("HOW", how)
        monkeypatch.setenv("SAYS", says)
        runner = pytester.runpytest_subprocess if subprocess else pytester.runpytest
        return runner("-q", *options)

    return run


def _bytes(pytester):
    return {p.name: p.read_bytes() for p in pytester.path.glob("tests/cassettes/*")}


def _tape(pytester):
    store = FileStore(pytester.path / "tests/cassettes")
    (name,) = store.names()
    return [json.loads(line) for line in store.read_lines(name)]


@pytest.mark.parametrize("keep", ["missing", "overwrite"])
def test_a_first_recording_is_kept_and_fails_the_same_way(pytester, run, keep):
    result = run("fail", "--llmtivo=record-new", f"--llmtivo-keep-failed={keep}")
    result.assert_outcomes(failed=1)
    result.stdout.fnmatch_lines(["*test_one: failed, recording kept"])
    assert [line.get("outcome") for line in _tape(pytester)] == ["failed", None]

    before = _bytes(pytester)
    again = run("fail", f"--llmtivo-keep-failed={keep}")
    again.assert_outcomes(failed=1)
    again.stdout.fnmatch_lines(["*the model was wrong*", "2 replayed, 0 recorded"])
    again.stdout.no_fnmatch_line("*recording kept*")
    assert _bytes(pytester) == before


def test_by_default_it_is_discarded(pytester, run):
    run("fail", "--llmtivo=record").assert_outcomes(failed=1)
    assert _bytes(pytester) == {}


@pytest.mark.parametrize("mode", ["record", "replay-or-record"])
def test_missing_leaves_an_existing_tape_alone(pytester, run, mode):
    run("pass", "--llmtivo=record").assert_outcomes(passed=1)
    before = _bytes(pytester)
    # the stream is new, so replay-or-record has something to record too
    result = run("fail stream", f"--llmtivo={mode}", "--llmtivo-keep-failed=missing", says="y")
    result.assert_outcomes(failed=1)
    result.stdout.no_fnmatch_line("*recording kept*")
    assert _bytes(pytester) == before


def test_overwrite_replaces_it_and_says_so(pytester, run):
    run("pass", "--llmtivo=record").assert_outcomes(passed=1)
    result = run("fail", "--llmtivo=record", "--llmtivo-keep-failed=overwrite", says="y")
    result.stdout.fnmatch_lines(["*test_one: failed, recording kept, replacing its tape"])
    assert [line["response"] for line in _tape(pytester)] == ["y", "y"]


@pytest.mark.parametrize("how", ["early", "skip", "interrupt", "teardown", "fail teardown"])
def test_anything_else_leaves_the_tape_alone(pytester, run, how):
    run("pass", "--llmtivo=record").assert_outcomes(passed=1)
    before = _bytes(pytester)
    options = ("--llmtivo=record", "--llmtivo-keep-failed=overwrite")
    run(how, *options, says="y", subprocess=how == "interrupt")
    after = {name: data for name, data in _bytes(pytester).items() if "partial" not in name}
    assert after == before


@pytest.mark.parametrize("mode", ["record", "replay-or-record"])
def test_a_passing_recording_clears_the_mark(pytester, run, mode):
    run("fail", "--llmtivo=record", "--llmtivo-keep-failed=missing")
    run("pass stream", f"--llmtivo={mode}").assert_outcomes(passed=1)
    assert not any("outcome" in line for line in _tape(pytester))


def test_replaying_does_not_clear_it(pytester, run):
    run("fail", "--llmtivo=record", "--llmtivo-keep-failed=missing")
    before = _bytes(pytester)
    run("pass", "--llmtivo=record-new").assert_outcomes(passed=1)
    assert _bytes(pytester) == before


def test_a_stream_left_open_is_enough_to_keep():
    store = MemoryStore()
    recorder = Recorder(store, "t", mode=Mode.RECORD, staged=True)
    stream = recorder.stream({"model": "m", "messages": "s"}, lambda: iter("abc"))
    next(stream)
    assert recorder.commit_failed(overwrite=False)
    assert Cassette(store, "t").outcome == "failed"


ASYNC = """
import asyncio
import os

async def answer(q):
    if q == "b" and os.environ["HOW"] == "slow":
        await asyncio.sleep(5)
    return object() if q == "b" and os.environ["HOW"] == "odd" else q

def test_one(llmtivo):
    async def go():
        for q in "abc":
            call = llmtivo.recorder.acall({"model": "m", "messages": q}, lambda: answer(q))
            await asyncio.wait_for(call, 0.2)
    asyncio.run(go())
"""


@pytest.mark.parametrize("how", ["slow", "odd"])
@pytest.mark.parametrize("keep", ["missing", "overwrite"])
def test_a_recording_that_lacks_a_call_is_never_kept(pytester, monkeypatch, how, keep):
    """Replaying it would end in a miss at that call, not the way the test failed."""
    pytester.makepyfile(ASYNC)
    options = ("--llmtivo=record", f"--llmtivo-keep-failed={keep}")
    monkeypatch.setenv("HOW", how)
    result = pytester.runpytest(*options)
    result.stdout.fnmatch_lines(["*test_one: failed, recording NOT kept: a call in it was never*"])
    assert _bytes(pytester) == {}

    monkeypatch.setenv("HOW", "fine")
    pytester.runpytest("--llmtivo=record").assert_outcomes(passed=1)
    before = _bytes(pytester)
    monkeypatch.setenv("HOW", how)
    pytester.runpytest(*options).assert_outcomes(failed=1)
    assert _bytes(pytester) == before


def test_the_command_line_says_it_and_migrating_keeps_it(tmp_path, capsys):
    store = FileStore(tmp_path)
    recorder = Recorder(store, "t", mode=Mode.RECORD, staged=True)
    recorder.call({"model": "m", "messages": "q"}, lambda: "a")
    recorder.commit_failed(overwrite=False)
    (line,) = store.read_lines("t")
    store.delete("t")
    store.append_line("t", json.dumps({**json.loads(line), "schema": 2}))

    assert main(["migrate", str(tmp_path)]) == 0
    assert "bytes" in capsys.readouterr().out
    main(["ls", str(tmp_path)])
    assert "m (failed when recorded)" in capsys.readouterr().out
    main(["show", str(tmp_path / "t.jsonl.zst")])
    assert capsys.readouterr().out.startswith("(failed when recorded)\n\n#1 m\n")


def test_xdist_workers_report_what_they_kept():
    total = Report(kept={"a": "kept"})
    total.merge(Report(kept={"b": "kept"}).data())
    assert total.kept == {"a": "kept", "b": "kept"}
