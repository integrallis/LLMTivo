"""#23: an agent re-sends its whole history, and the tape must not store or digest it every time."""

from __future__ import annotations

import json

import pytest
from notes import Notes

from llmtivo import FileStore, MemoryStore, Mode, Recorder
from llmtivo.cassette import Cassette, Interaction
from llmtivo.keys import Fingerprinter, fingerprint


def converse(recorder: Recorder, notes: Notes, turns: int) -> list[str]:
    """Each turn quotes every note read so far, and reads the next one."""
    history: list[dict[str, str]] = []
    answers = []
    for n in range(turns):
        history.append({"role": "user", "content": f"What does note {n} say? " * 20})
        request = {"model": "notes", "messages": list(history)}
        answers.append(recorder.call(request, lambda n=n: notes.read(f"n{n}")))
        history.append({"role": "assistant", "content": answers[-1]})
    return answers


@pytest.fixture
def notes(tmp_path):
    return Notes(tmp_path, **{f"n{n}": f"note {n} says {'word ' * 100}{n}" for n in range(80)})


def written(notes: Notes, turns: int) -> int:
    store = MemoryStore()  # never compacts, so this is everything that was written
    converse(Recorder(store, "t", mode=Mode.RECORD), notes, turns)
    return store.size_bytes("t")


def test_twice_the_turns_write_twice_the_tape(notes):
    assert written(notes, 80) < 2.2 * written(notes, 40)


def test_the_whole_history_is_still_on_the_tape(notes):
    store = MemoryStore()
    live = converse(Recorder(store, "t", mode=Mode.RECORD), notes, 10)
    last = Cassette(store, "t").load()[-1].request["messages"]
    assert [m["content"] for m in last if m["role"] == "assistant"] == live[:-1]
    assert converse(Recorder(store, "t", mode=Mode.REPLAY), notes, 10) == live


def test_a_message_edited_in_place_is_a_changed_question():
    ask = Fingerprinter()
    message = {"role": "user", "content": "a"}
    request = {"model": "m", "messages": [message]}
    before = ask(request)
    message["content"] = "b"
    assert ask(request) == fingerprint(request) != before


def test_numbers_that_compare_equal_are_not_confused():
    ask = Fingerprinter()
    asked = [{"messages": [{"role": "user", "content": "a", "flag": v}]} for v in (1, True, 1.0)]
    assert [ask(a) for a in asked] == [fingerprint(a) for a in asked]
    assert len({ask(a) for a in asked}) == 3


def interaction(ordinal: int, *messages: object) -> Interaction:
    return Interaction(ordinal, "f", {"messages": list(messages)}, "ok")


@pytest.mark.parametrize(
    "histories",
    [
        pytest.param([["a" * 200], ["a" * 200, "b"], ["a" * 200, "c", "b"]], id="branches"),
        pytest.param([[{"n": 1}], [{"n": True}], [{"n": 1.0}]], id="equal-but-different"),
        pytest.param([[{"__llmtivo_ref__": "x"}], [{"__llmtivo_same__": 1}]], id="looks-like-ours"),
        pytest.param([["x"], [], ["x", "y"], ["x"]], id="shrinks"),
    ],
)
def test_any_history_reads_back_exactly(histories):
    store = MemoryStore()
    tape = Cassette(store, "t")
    for n, history in enumerate(histories, 1):
        tape.append(interaction(n, *history))
    read = [item.request["messages"] for item in Cassette(store, "t").load()]
    assert json.dumps(read) == json.dumps(histories)


def test_what_follows_a_response_that_could_not_be_written_still_reads():
    store = MemoryStore()
    tape = Cassette(store, "t")
    long = "a" * 200
    with pytest.raises(TypeError):
        tape.append(Interaction(1, "f", {"messages": [long]}, object()))
    tape.append(interaction(1, long))
    assert Cassette(store, "t").load()[0].request == {"messages": [long]}


def test_a_tape_that_lost_its_last_line_still_reads(tmp_path, notes):
    store = FileStore(tmp_path / "tapes")
    converse(Recorder(store, "t", mode=Mode.RECORD), notes, 5)
    [path] = (tmp_path / "tapes").iterdir()
    path.write_bytes(path.read_bytes()[:-10])
    with pytest.warns(UserWarning, match="ends mid-write"):
        assert len(Cassette(store, "t").load()) == 4
