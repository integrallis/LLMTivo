"""#44: which release answered, as opposed to which name was asked for."""

from __future__ import annotations

import pytest

from llmtivo import FileStore, MemoryStore, Mode, Recorder
from llmtivo.cli import main
from llmtivo.reporting import Report
from llmtivo.served import differs, moved, moved_on, served

pytest_plugins = ["pytester"]


@pytest.mark.parametrize(
    ("response", "name"),
    [
        ({"model": "m-1", "choices": []}, "m-1"),
        ({"__llmtivo__": "x:Y", "fields": {"model": "m-1", "usage": None}}, "m-1"),
        ({"content": "", "response_metadata": {"model_name": "m-1"}}, "m-1"),
        ({"status": 200, "body": {"modelVersion": "m-1"}}, "m-1"),
        ([{"status": 200}, {"sse": {"data": {"message": {"model": "m-1"}}}}], "m-1"),
        ([{"sse": {"data": {"response": {"model": "m-1"}}}}], "m-1"),
        (
            [{"model": "", "choices": []}, {"model": "m-1", "choices": []}],
            "m-1",
        ),  # Azure's first chunk
        ([{"line": {"model": "m-1"}}], "m-1"),
        # what was said is not who said it
        ({"content": [{"model": "car"}], "tool_calls": [{"args": {"model": "car"}}]}, ""),
        ({"__llmtivo__": "app:Car", "fields": {"make": "Ford", "model": "Focus"}}, ""),
        ({"make": "Ford", "model": "Focus"}, ""),
        ({"model": {"nested": 1}, "usage": {}}, ""),
        ("text", ""),
        (None, ""),
    ],
)
def test_it_is_read_from_every_shape_of_answer(response, name):
    assert served(response) == name


@pytest.mark.parametrize(
    ("requested", "name", "different"),
    [
        ("gpt-4o", "gpt-4o", False),
        ("openai/gpt-4o", "gpt-4o", False),
        ("gpt-4o", "gpt-4o-2024-08-06", True),
        ("my-gpt-4o", "gpt-4o", True),
        ("openai:gpt-4o", "gpt-4o", False),
        ("gpt-4o", "openai/gpt-4o", False),
        ("qwen2.5-coder:3b", "qwen2.5-coder:7b", True),
        ("gpt-4o", "", False),
    ],
)
def test_a_prefix_is_no_difference(requested, name, different):
    assert differs(requested, name) is different


@pytest.mark.parametrize(
    ("before", "now", "changed"),
    [
        ({"a-2024-01-01"}, {"a-2025-01-01"}, [("a", "a-2024-01-01", "a-2025-01-01")]),
        ({"a"}, {"b"}, [("a", "a", "b")]),
        ({"a"}, {"a-mini"}, [("a", "a", "a-mini")]),
        # the same release may have been named less exactly
        ({"a"}, {"a-2025-01-01"}, []),
        ({"a-20250101"}, {"x/a"}, []),
        # only what is new
        ({"a-001"}, {"a-001", "a-002"}, [("a", "a-001", "a-002")]),
        ({"a-001", "a-002"}, {"a-001"}, []),
    ],
)
def test_what_counts_as_a_change(before, now, changed):
    assert moved({"a": before}, {"a": now}) == changed


def test_a_model_that_was_unknown_or_is_now_is_not_a_change():
    assert moved({}, {"a": {"a-1"}}) == moved({"a": {"a-1"}}, {}) == []


TEST = """
import os
import pytest

@pytest.mark.parametrize("n", [1, 2])
def test_it(llmtivo, n):
    answer = {"model": os.environ["SERVED"], "output": "hi"}
    for q in os.environ["ASKS"]:
        llmtivo.call({"model": "a", "messages": q}, lambda: answer)
    assert "bad" not in os.environ["SERVED"]
"""


@pytest.fixture
def run(pytester, monkeypatch):
    pytester.makepyfile(test_m=TEST)

    def run(served, *options, asks="q"):
        monkeypatch.setenv("SERVED", served)
        monkeypatch.setenv("ASKS", asks)
        return pytester.runpytest_subprocess("-q", *options)

    return run


@pytest.mark.parametrize("workers", [[], ["-n", "2"]], ids=["alone", "xdist"])
def test_re_recording_says_that_the_release_changed(run, workers):
    first = run("a-001", "--llmtivo=record", *workers)
    first.stdout.no_fnmatch_line("*was served by*")
    again = run("a-002", "--llmtivo=record", *workers)
    again.assert_outcomes(passed=2)
    again.stdout.fnmatch_lines(
        ["a was served by a-001, now a-002: test_m.py::test_it?1?, test_m.py::test_it?2?"]
    )
    run("a-002", "--llmtivo=record").stdout.no_fnmatch_line("*was served by*")
    run("a-003").stdout.no_fnmatch_line("*was served by*")  # replaying


def test_it_says_so_when_the_test_then_fails(run):
    run("a-001", "--llmtivo=record")
    result = run("bad", "--llmtivo=record")
    result.assert_outcomes(failed=2)
    result.stdout.fnmatch_lines(["a was served by a-001, now bad: *"])


def test_a_stream_the_test_left_open_counts(pytester, monkeypatch):
    pytester.makepyfile(
        """
        import os

        held = []

        def test_it(llmtivo):
            said = {"model": os.environ["SERVED"], "choices": []}
            stream = llmtivo.recorder.stream({"model": "a", "messages": "q"}, lambda: iter([said, 1]))
            held.append(stream)
            next(stream)
        """
    )
    monkeypatch.setenv("SERVED", "a-001")
    pytester.runpytest("--llmtivo=record")
    monkeypatch.setenv("SERVED", "a-002")
    result = pytester.runpytest("--llmtivo=record")
    result.stdout.fnmatch_lines(["0 replayed, 1 recorded", "a was served by a-001, now a-002: *"])


def test_a_call_added_to_a_tape_counts(run):
    run("a-001", "--llmtivo=record")
    result = run("a-002", "--llmtivo=replay-or-record", asks="qr")
    result.stdout.fnmatch_lines(["a was served by a-001, now a-002: *"])


def test_an_unreadable_old_tape_does_not_stop_its_replacement():
    store = MemoryStore()
    for line in ("{}", "not json", '{"schema": 99}'):
        store.append_line("t", line)
        recorder = Recorder(store, "t", mode=Mode.RECORD, staged=True)
        recorder.call({"model": "a", "messages": "q"}, lambda: {"model": "a-1", "output": ""})
        assert moved_on(recorder.cassette) == []
        recorder.discard()
        store.delete("t")


def test_the_command_line_names_it(tmp_path, capsys):
    recorder = Recorder(FileStore(tmp_path), "t", mode=Mode.RECORD)
    recorder.call({"model": "x/a", "messages": "q"}, lambda: {"model": "a-001", "output": "hi"})
    recorder.call({"model": "x/b", "messages": "q"}, lambda: {"model": "b", "output": "hi"})
    recorder.finish()
    main(["ls", str(tmp_path)])
    assert capsys.readouterr().out.rstrip().endswith("x/a (served by a-001), x/b")
    main(["show", str(tmp_path / "t.jsonl.zst")])
    out = capsys.readouterr().out
    assert "#1 x/a (served by a-001)\n" in out
    assert "#2 x/b\n" in out


def test_reports_are_merged():
    total = Report(moved={"x": ["a"]})
    total.merge(Report(moved={"x": ["b"], "y": ["c"]}).data())
    assert total.moved == {"x": ["a", "b"], "y": ["c"]}
