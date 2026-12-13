"""Whatever a successful run leaves on the tape must replay that same run."""

from __future__ import annotations

from notes import Notes

from llmtivo import MemoryStore, Mode, Recorder, patched


def test_a_drifted_run_can_be_replayed(tmp_path):
    notes = Notes(tmp_path, a="1", b="2", c="3", x="4")
    store = MemoryStore()

    def run(mode: Mode, names: str) -> list[str]:
        with patched(Notes, "read", Recorder(store, "t", mode=mode)):
            return [notes.read(name) for name in names]

    run(Mode.RECORD, "abc")
    assert run(Mode.REPLAY_OR_RECORD, "bxc") == ["2", "4", "3"]
    assert run(Mode.REPLAY, "bxc") == ["2", "4", "3"]
