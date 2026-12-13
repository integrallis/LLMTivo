"""Defects found reviewing PR #37. Each test names the review finding it reproduces."""

from __future__ import annotations

import base64
import json
import socket
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from notes import Notes

from llmtivo import FileStore, MemoryStore, Mode, Recorder, fingerprint, patched
from llmtivo.cassette import test_id_to_name as to_name
from llmtivo.guard import NetworkBlocked, blocked_network
from llmtivo.keys import fingerprint_v1

pytest_plugins = ["pytester"]

SECRET = "planted-secret-value"


def _stored(store: MemoryStore) -> str:
    return "\n".join(store.read_lines("t"))


# ---- 1. flattened test ids collide -------------------------------------------------------


@pytest.mark.parametrize(
    ("one", "other"),
    [("t.py::test_x[a]", "t.py::test_x_a"), ("a/b.py::test_x", "a_b.py::test_x")],
    ids=["brackets", "directories"],
)
def test_1_different_ids_never_share_a_name(one, other):
    assert to_name(one) != to_name(other)


COLLIDING = """
import pytest
from pathlib import Path

class Notes:
    def read(self, path): return Path(path).read_text()

@pytest.mark.parametrize("name", ["a"])
def test_x(llmtivo, name):
    with llmtivo.patch(Notes, "read"):
        assert Notes().read("one.txt") == "one"

def test_x_a(llmtivo):
    with llmtivo.patch(Notes, "read"):
        assert Notes().read("two.txt") == "two"
"""


def test_1_both_tests_replay_after_recording(pytester):
    pytester.makepyfile(test_m=COLLIDING)
    pytester.maketxtfile(one="one", two="two")
    pytester.runpytest("-q", "--llmtivo=record").assert_outcomes(passed=2)
    pytester.runpytest("-q", "--llmtivo=replay").assert_outcomes(passed=2)


# ---- 2. false values vanish from the fingerprint -----------------------------------------


def _schema(**more: Any) -> dict[str, Any]:
    schema = {"type": "object", "properties": {"a": {"type": "boolean"}}, **more}
    return {"model": "m", "messages": "q", "response_format": {"schema": schema}}


@pytest.mark.parametrize(
    "changed",
    [
        _schema(additionalProperties=False),
        _schema(properties={"a": {"type": "boolean", "default": False}}),
        {**_schema(), "think": False},
    ],
    ids=["additionalProperties", "default", "think"],
)
def test_2_a_false_value_is_part_of_the_question(changed):
    assert fingerprint(changed) != fingerprint(_schema())


def test_2_not_streaming_is_still_the_default():
    assert fingerprint({**_schema(), "stream": False}) == fingerprint(_schema())


# ---- 3, 4, 5. secrets that still reach the tape ------------------------------------------


def test_3_the_model_name_is_redacted(tmp_path):
    notes, store = Notes(tmp_path, a="hello"), MemoryStore()
    recorder = Recorder(
        store, "t", mode=Mode.RECORD, redact=lambda text: text.replace("acme-internal", "<model>")
    )
    recorder.call({"model": "acme-internal-7b"}, lambda: notes.read("a"))
    assert "acme-internal" not in _stored(store)


def _decoded_bytes(value: Any) -> bytes:
    """Every byte payload on a tape, as anyone holding the tape could read it."""
    if isinstance(value, dict):
        own = base64.b64decode(value["base64"]) if "base64" in value else b""
        return own + b"".join(_decoded_bytes(v) for v in value.values())
    if isinstance(value, list):
        return b"".join(_decoded_bytes(v) for v in value)
    return b""


def test_4_a_secret_in_bytes_is_redacted(tmp_path):
    Notes(tmp_path, env=f"TOKEN={SECRET}")
    store = MemoryStore()
    recorder = Recorder(store, "t", mode=Mode.RECORD, secrets=[SECRET])
    recorder.call({"tool": "read"}, (tmp_path / "env").read_bytes)
    assert SECRET.encode() not in _decoded_bytes(json.loads(_stored(store)))


def test_4_a_secret_in_the_bytes_of_an_error_is_redacted(tmp_path):
    notes = Notes(tmp_path, env=f"TOKEN={SECRET}".encode() + b"\xff")
    store = MemoryStore()
    with (
        patched(Notes, "read", Recorder(store, "t", mode=Mode.RECORD, secrets=[SECRET])),
        pytest.raises(UnicodeDecodeError),
    ):
        notes.read("env")
    assert SECRET.encode() not in _decoded_bytes(json.loads(_stored(store)))


def test_5_a_secret_split_across_interleaved_choices_is_redacted():
    from openai.types.chat import ChatCompletionChunk

    def chunk(index: int, text: str) -> ChatCompletionChunk:
        choice = {"index": index, "delta": {"content": text}, "finish_reason": None}
        return ChatCompletionChunk.model_validate(
            {
                "id": "c",
                "created": 0,
                "model": "m",
                "object": "chat.completion.chunk",
                "choices": [choice],
            }
        )

    chunks = [chunk(0, "planted-"), chunk(1, "noise"), chunk(0, "secret-value")]
    store = MemoryStore()
    recorder = Recorder(store, "t", mode=Mode.RECORD, secrets=[SECRET])
    list(recorder.stream({"model": "m"}, lambda: iter(chunks)))
    replayed = Recorder(store, "t", mode=Mode.REPLAY).stream({"model": "m"}, lambda: iter(()))
    first = [c.choices[0].delta.content for c in replayed if c.choices[0].index == 0]
    assert SECRET not in "".join(first)


# ---- 6. an inner guard silences the outer one --------------------------------------------


def test_6_the_outer_observer_hears_about_an_inner_refusal():
    heard: list[str] = []
    with (
        blocked_network(on_block=lambda host, _error: heard.append(host)),
        blocked_network(),
        pytest.raises(NetworkBlocked),
    ):
        socket.create_connection(("192.0.2.1", 80), timeout=0.2)
    assert heard == ["192.0.2.1"]


# ---- 7. old LiteLLM tapes ----------------------------------------------------------------


def test_7_requests_can_still_be_described_the_old_way():
    """Digests made by the `litellm_request` of 0.1.7."""
    from llmtivo.litellm import litellm_embedding_request, litellm_request

    embedding = litellm_embedding_request(None, (), {"model": "e", "input": ["cat"]})
    positional = litellm_request(None, ("m", [{"role": "user", "content": "hi"}]), {})
    for request, old in (
        (embedding, {"model": "e"}),
        (positional, {"model": "", "messages": "m"}),
    ):
        assert fingerprint_v1(getattr(request, "legacy", request)) == fingerprint_v1(old)


# ---- 8. a failing teardown costs the tape ------------------------------------------------

TEARDOWN = """
import os
import pytest
from pathlib import Path

class Notes:
    def read(self, path): return Path(path).read_text()

@pytest.fixture
def resource():
    yield
    assert not os.environ.get("BREAK_TEARDOWN")

def test_one({order}):
    with llmtivo.patch(Notes, "read"):
        Notes().read("note.txt")
"""


@pytest.mark.parametrize("order", ["resource, llmtivo", "llmtivo, resource"])
def test_8_a_failed_teardown_keeps_the_previous_tape(pytester, monkeypatch, order):
    pytester.makepyfile(test_m=TEARDOWN.replace("{order}", order))
    pytester.maketxtfile(note="one")
    pytester.runpytest("-q", "--llmtivo=record").assert_outcomes(passed=1)
    (tape,) = pytester.path.glob("tests/cassettes/*.jsonl.zst")
    before = tape.read_bytes()

    pytester.maketxtfile(note="two")
    monkeypatch.setenv("BREAK_TEARDOWN", "1")
    pytester.runpytest("-q", "--llmtivo=record").assert_outcomes(passed=1, errors=1)
    assert tape.read_bytes() == before


# ---- 9. a returned stream nobody finished ------------------------------------------------


class Database:
    def __init__(self, path: Path) -> None:
        self._connection = sqlite3.connect(path)
        self._connection.executescript(
            "create table if not exists t (n); delete from t; insert into t values (1), (2), (3);"
        )
        self.cursor: sqlite3.Cursor | None = None

    def query(self, sql: str) -> sqlite3.Cursor:
        """Rows as they are read: an iterator with a `close`, as an SDK's stream is."""
        self.cursor = self._connection.execute(sql)
        return self.cursor


def _query(store: FileStore, mode: Mode, database: Database, use) -> None:
    recorder = Recorder(store, "t", mode=mode)
    with patched(Database, "query", recorder):
        rows = database.query("select n from t")
        use(rows)
    # while `rows` is still referenced, so this is not the garbage collector's doing
    assert recorder.stats.total == 1
    assert len(recorder.cassette) == 1


def test_9_closing_an_unread_stream_closes_the_live_one(tmp_path):
    database = Database(tmp_path / "db")
    _query(FileStore(tmp_path), Mode.RECORD, database, lambda rows: rows.close())
    with pytest.raises(sqlite3.ProgrammingError, match="closed cursor"):
        next(database.cursor)


@pytest.mark.parametrize(
    "use",
    [lambda rows: rows.close(), lambda rows: None, lambda rows: next(rows)],
    ids=["closed-unread", "ignored", "partly-read"],
)
def test_9_an_unfinished_stream_replays(tmp_path, use):
    database, store = Database(tmp_path / "db"), FileStore(tmp_path)
    _query(store, Mode.RECORD, database, use)
    _query(store, Mode.REPLAY, database, use)


# ---- 10. a redacted answer that comes back as a question ---------------------------------


@pytest.mark.parametrize(
    "options",
    [{"secrets": [SECRET]}, {"redact": lambda text: text.replace(SECRET, "<gone>")}],
    ids=["secrets", "hook"],
)
def test_10_a_redacted_answer_quoted_in_the_next_request_replays(tmp_path, options):
    notes, store = Notes(tmp_path, env=f"TOKEN={SECRET}", reply="ok"), MemoryStore()
    for mode in (Mode.RECORD, Mode.REPLAY):
        recorder = Recorder(store, "t", mode=mode, **options)
        found = recorder.call({"tool": "read", "args": "env"}, lambda: notes.read("env"))
        question = {"model": "m", "messages": [{"role": "user", "content": found}]}
        assert recorder.call(question, lambda: notes.read("reply")) == "ok"
    assert SECRET not in _stored(store)
