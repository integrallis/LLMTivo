"""#25: finding a recording does not search the tape, and a tape is compacted once."""

from __future__ import annotations

import pytest
from notes import Notes

from llmtivo import CassetteMiss, FileStore, MemoryStore, Mode, Recorder, patched
from llmtivo.cassette import Cassette

pytest_plugins = ["pytester"]


class CountingStore(FileStore):
    """The real store, keeping count."""

    compactions = 0

    def compact(self, name: str) -> None:
        self.compactions += 1
        super().compact(name)


def test_a_recorder_compacts_only_what_is_new(tmp_path):
    store, notes = CountingStore(tmp_path / "tapes"), Notes(tmp_path, a="one")
    recorder = Recorder(store, "t", mode=Mode.RECORD)
    with patched(Notes, "read", recorder):
        notes.read("a")
    for _ in range(5):
        with patched(Notes, "read", recorder):
            pass
    recorder.finish()
    assert store.compactions == 1


def test_the_plugin_compacts_once_per_test(pytester):
    pytester.makeconftest(
        """
        import pytest
        from llmtivo import FileStore

        class CountingStore(FileStore):
            def compact(self, name):
                print("COMPACTED", name)
                super().compact(name)

        @pytest.fixture(scope="session")
        def llmtivo_store(tmp_path_factory):
            return CountingStore(tmp_path_factory.mktemp("tapes"))
        """
    )
    pytester.makepyfile(
        """
        from pathlib import Path

        def test_reads(llmtivo, tmp_path):
            (tmp_path / "a").write_text("one")
            for _ in range(10):
                with llmtivo.patch(Path, "read_text", build_request=lambda p, a, k: {"q": "a"}):
                    (tmp_path / "a").read_text()
        """
    )
    result = pytester.runpytest("--llmtivo=record", "-s")
    result.assert_outcomes(passed=1)
    assert result.stdout.str().count("COMPACTED") == 1


def ask(recorder: Recorder, notes: Notes, names: list[str]) -> list[str]:
    return [recorder.call({"messages": n}, lambda n=n: notes.read(n)) for n in names]


def test_identical_questions_keep_their_own_answers_in_any_order(tmp_path):
    """The index has to make the choices the search made: position first, then the earliest."""
    store, notes = MemoryStore(), Notes(tmp_path, a="1", b="2")
    recorder = Recorder(store, "t", mode=Mode.RECORD)
    for text in ("first", "second", "third"):
        (tmp_path / "a").write_text(text)
        ask(recorder, notes, ["a"])
    ask(recorder, notes, ["b"])

    assert ask(Recorder(store, "t", mode=Mode.REPLAY), notes, ["a", "a", "a", "b"]) == [
        *("first", "second", "third"),
        "2",
    ]
    # `b` took place 1 without being the answer recorded there, so `a` at 2 and 3 still match by
    # position, and the one left over goes to whoever asks last
    assert ask(Recorder(store, "t", mode=Mode.REPLAY), notes, ["b", "a", "a", "a"]) == [
        *("2", "second", "third"),
        "first",
    ]


def test_a_recording_is_served_once(tmp_path):
    store, notes = MemoryStore(), Notes(tmp_path, a="1")
    ask(Recorder(store, "t", mode=Mode.RECORD), notes, ["a"])
    replay = Recorder(store, "t", mode=Mode.REPLAY)
    assert ask(replay, notes, ["a"]) == ["1"]
    assert replay.unplayed == 0
    with pytest.raises(CassetteMiss):
        ask(replay, notes, ["a"])


def test_every_frame_of_an_uncompacted_tape_is_read(tmp_path):
    """Frames are found across the edges of the slices a file is read in."""
    store = FileStore(tmp_path)
    lines = [f'{{"ordinal": {n}, "text": "{str(n) * (n % 700)}"}}' for n in range(3000)]
    for line in lines:
        store.append_line("t", line)
    assert store.size_bytes("t") > 2 * (1 << 16)
    assert store.read_lines("t") == lines
    assert len(Cassette(MemoryStore(), "t")) == 0
