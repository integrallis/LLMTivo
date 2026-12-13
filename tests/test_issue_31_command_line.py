"""#31: tapes can be listed, read, compared, searched, upgraded and pruned."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from notes import Notes

from llmtivo import FileStore, Mode, Recorder
from llmtivo.cassette import Cassette
from llmtivo.cli import main
from llmtivo.transcript import transcript

pytest_plugins = ["pytester"]

LEGACY = Path(__file__).parent / "integration" / "legacy" / "embedding-0.1.7.jsonl.zst"


@pytest.fixture
def notes(tmp_path):
    return Notes(tmp_path, sky="blue", sea="deep")


@pytest.fixture
def tapes(tmp_path):
    return tmp_path / "tapes"


def record(tapes: Path, name: str, notes: Notes, *asked: str, **options: Any) -> Path:
    recorder = Recorder(FileStore(tapes), name, mode=Mode.RECORD, **options)
    history: list[dict[str, str]] = []
    for question in asked:
        history.append({"role": "user", "content": f"what is the {question}?"})
        request = {"model": "notes", "messages": list(history)}
        answer = recorder.call(request, lambda q=question: notes.read(q))
        history.append({"role": "assistant", "content": answer})
    recorder.finish()
    return tapes / f"{name}.jsonl.zst"


def test_show_says_each_thing_once(tapes, notes, capsys):
    path = record(tapes, "t", notes, "sky", "sea")
    assert main(["show", str(path)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "#1 notes",
        "  > user: what is the sky?",
        "  < blue",
        "",
        "#2 notes",
        "  ... 1 earlier message(s)",
        "  > assistant: blue",
        "  > user: what is the sea?",
        "  < deep",
    ]


def test_ls(tapes, notes, capsys):
    record(tapes, "one", notes, "sky")
    record(tapes, "two", notes, "sky", "sea")
    assert main(["ls", str(tapes)]) == 0
    _, *rows = capsys.readouterr().out.splitlines()
    assert [(r.split()[0], *r.split()[2:]) for r in rows] == [
        ("1", "today", "one", "notes"),
        ("2", "today", "two", "notes"),
    ]


def test_diff(tapes, notes, capsys):
    one, two = record(tapes, "one", notes, "sky"), record(tapes, "two", notes, "sea")
    assert main(["diff", str(one), str(one)]) == 0
    assert capsys.readouterr().out == ""
    assert main(["diff", str(one), str(two)]) == 1
    changes = capsys.readouterr().out
    assert "-  < blue" in changes
    assert "+  < deep" in changes


def test_scan_finds_a_secret_without_printing_it(tapes, tmp_path, monkeypatch, capsys):
    secret = "hunter2-hunter2"
    record(tapes, "t", Notes(tmp_path, sky=f"log in with {secret}"), "sky")
    assert main(["scan", str(tapes)]) == 0
    monkeypatch.setenv("SOME_API_KEY", secret)  # now it is known to be one
    assert main(["scan", str(tapes)]) == 1
    said = capsys.readouterr().out
    assert "t #1: response" in said
    assert secret not in said


def test_scan_finds_one_split_across_a_stream(tapes, tmp_path, monkeypatch, capsys):
    recorder = Recorder(FileStore(tapes), "t", mode=Mode.RECORD)
    notes = Notes(tmp_path, key="hunter2-\nhunter2\n")
    list(recorder.stream({"messages": "key"}, lambda: notes.lines("key")))
    monkeypatch.setenv("SOME_API_KEY", "hunter2-hunter2")
    assert main(["scan", str(tapes)]) == 1
    assert "hunter2" not in capsys.readouterr().out


def test_migrate_rewrites_an_old_tape_without_changing_what_it_says(tapes, capsys):
    tapes.mkdir()
    path = tapes / "old.jsonl.zst"
    path.write_bytes(LEGACY.read_bytes())
    before = Cassette(FileStore(tapes), "old").load()
    assert main(["migrate", str(tapes)]) == 0
    said = capsys.readouterr().out
    assert "old: " in said
    assert "re-record to update" in said
    store = FileStore(tapes)
    assert json.loads(store.read_lines("old")[0])["schema"] == 3
    after = Cassette(store, "old").load()
    assert [(i.ordinal, i.fingerprint, i.fp, i.request, i.response) for i in after] == [
        (i.ordinal, i.fingerprint, i.fp, i.request, i.response) for i in before
    ]
    assert [p.name for p in tapes.iterdir()] == ["old.jsonl.zst"], "nothing is left behind"
    written = path.read_bytes()
    main(["migrate", str(tapes)])
    assert path.read_bytes() == written, "and once is enough"


@pytest.mark.parametrize("name", ["nope.jsonl.zst", "notes.txt"])
def test_what_is_not_a_tape_is_said_so(tmp_path, capsys, name):
    (tmp_path / "notes.txt").write_text("hi")
    assert main(["show", str(tmp_path / name)]) == 2
    assert "tape" in capsys.readouterr().err


def test_git_shows_a_readable_diff(tapes, notes, tmp_path):
    """The setup the README gives, in a real repository."""

    def git(*args: str) -> str:
        who = ["-c", "user.name=t", "-c", "user.email=t@example.com", "-c", "core.autocrlf=false"]
        done = subprocess.run(
            ["git", *who, *args], cwd=tmp_path, check=True, capture_output=True, encoding="utf-8"
        )
        return done.stdout

    git("init", "-q")
    (tmp_path / ".gitattributes").write_text("*.jsonl.zst binary diff=llmtivo\n")
    show = f'"{Path(sys.executable).as_posix()}" -m llmtivo show'
    git("config", "diff.llmtivo.textconv", show)
    record(tapes, "t", notes, "sky")
    git("add", "-A")
    git("commit", "-qm", "one")
    record(tapes, "t", notes, "sea")
    changes = git("diff", "--", "tapes")
    assert "-  < blue" in changes
    assert "+  < deep" in changes


TESTS = """
    import pytest
    from pathlib import Path

    def read(llmtivo, tmp_path):
        (tmp_path / "a").write_text("one")
        with llmtivo.patch(Path, "read_text", build_request=lambda p, a, k: {"q": "a"}):
            assert (tmp_path / "a").read_text() == "one"

    def test_kept(llmtivo, tmp_path): read(llmtivo, tmp_path)

    @pytest.mark.parametrize("n", [1])
    def test_also_kept(llmtivo, tmp_path, n): read(llmtivo, tmp_path)
"""


@pytest.fixture
def suite(pytester):
    """A suite with three tapes, one of whose tests has since been deleted."""
    gone = "\n\n    def test_gone(llmtivo, tmp_path): read(llmtivo, tmp_path)\n"
    path = pytester.makepyfile(test_it=TESTS + gone)
    pytester.runpytest("--llmtivo=record").assert_outcomes(passed=3)
    path.write_text(path.read_text().partition("\n\ndef test_gone")[0])
    pytester.tapes = pytester.path / "tests" / "cassettes"
    assert len(list(pytester.tapes.iterdir())) == 3
    return pytester


def test_prune_lists_and_then_deletes(suite):
    listed = suite.runpytest("--llmtivo-prune")
    listed.stdout.fnmatch_lines(["abandoned: test_it.py_test_gone*", "Nothing was deleted*"])
    assert len(list(suite.tapes.iterdir())) == 3
    suite.runpytest("--llmtivo-prune=delete").stdout.fnmatch_lines(["deleted: *test_gone*"])
    assert len(list(suite.tapes.iterdir())) == 2
    suite.runpytest("--llmtivo-prune").stdout.fnmatch_lines(["Every tape belongs to a test."])
    suite.runpytest("--llmtivo=replay").assert_outcomes(passed=2)


def test_the_prune_command_does_the_same(suite):
    done = suite.run(sys.executable, "-m", "llmtivo", "prune", "--yes")
    done.stdout.fnmatch_lines(["deleted: *test_gone*"])
    assert len(list(suite.tapes.iterdir())) == 2


@pytest.mark.parametrize(
    "narrowed", [["test_it.py"], ["-k", "also"], ["--ignore=sub"], ["--deselect=test_it.py::x"]]
)
def test_prune_refuses_when_it_has_not_seen_every_test(suite, narrowed):
    result = suite.runpytest("--llmtivo-prune=delete", *narrowed)
    assert result.ret != 0
    assert "cannot tell" in result.stdout.str() + result.stderr.str()
    assert len(list(suite.tapes.iterdir())) == 3


def test_prune_refuses_when_a_file_does_not_import(suite):
    suite.makepyfile(test_broken="import nothing_like_this")
    suite.runpytest("--llmtivo-prune=delete")
    assert len(list(suite.tapes.iterdir())) == 3


def test_prune_keeps_a_tape_still_read_under_its_old_name(suite):
    [new] = suite.tapes.glob("*also_kept*")
    old = suite.tapes / "test_it.py_test_also_kept_1.jsonl.zst"
    new.rename(old)
    suite.runpytest("--llmtivo-prune=delete")
    assert old.exists()


def test_a_failed_call_is_shown(tapes, notes, capsys):
    recorder = Recorder(FileStore(tapes), "t", mode=Mode.RECORD)
    with pytest.raises(FileNotFoundError):
        recorder.call({"messages": "q"}, lambda: notes.read("nope"))
    assert "raises FileNotFoundError" in transcript(recorder.cassette.load())
