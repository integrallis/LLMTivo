"""A failure is part of what happened, so it belongs on the tape."""

from __future__ import annotations

import pytest
from notes import Notes

from llmtivo import MemoryStore, Mode, Recorder, patched


def test_an_error_the_app_recovers_from_replays(tmp_path):
    notes = Notes(tmp_path, backup="plan B")

    def app() -> tuple[int | None, str]:
        try:
            return None, notes.read("missing")
        except FileNotFoundError as error:
            return error.errno, notes.read("backup")

    store, seen = MemoryStore(), []
    for mode in (Mode.RECORD, Mode.REPLAY):
        with patched(Notes, "read", Recorder(store, "t", mode=mode)):
            seen.append(app())
    assert seen == [(2, "plan B")] * 2


def test_a_broken_stream_breaks_again_on_replay(tmp_path):
    notes = Notes(tmp_path, damaged=b"fine\n\xff\xfe\nnever reached\n")
    store = MemoryStore()
    for mode in (Mode.RECORD, Mode.REPLAY):
        seen = []
        with (
            pytest.raises(UnicodeDecodeError, match="invalid start byte"),
            patched(Notes, "lines", Recorder(store, "t", mode=mode)),
        ):
            for line in notes.lines("damaged"):
                seen.append(line)
        assert seen == ["fine"]
