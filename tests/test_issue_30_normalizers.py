"""#30: what differs on every run can be named, and a drift says what changed."""

from __future__ import annotations

import datetime

import pytest
from notes import Notes

from llmtivo import FingerprintDrift, MemoryStore, Mode, Recorder
from llmtivo.normalizers import ISO_DATES, PYTEST_TMP, UUIDS, Normalizers

pytest_plugins = ["pytester"]


@pytest.fixture
def notes(tmp_path):
    return Notes(tmp_path, a="one")


def asks(notes: Notes, store: MemoryStore, mode: Mode, request: dict, *normalizers) -> str:
    recorder = Recorder(store, "t", mode=mode, normalizers=normalizers)
    return recorder.call(request, lambda: notes.read("a"))


def dated(day: datetime.date) -> dict:
    return {"model": "m", "messages": [{"role": "system", "content": f"Today is {day}."}]}


TODAY, TOMORROW = datetime.date(2026, 12, 13), datetime.date(2026, 12, 14)


def test_a_prompt_with_the_date_replays_tomorrow(notes):
    store = MemoryStore()
    asks(notes, store, Mode.RECORD, dated(TODAY), ISO_DATES)
    assert asks(notes, store, Mode.REPLAY, dated(TOMORROW), ISO_DATES) == "one"


def test_the_tape_still_says_what_was_really_sent(notes):
    store = MemoryStore()
    asks(notes, store, Mode.RECORD, dated(TODAY), ISO_DATES)
    recorded = Recorder(store, "t", mode=Mode.REPLAY).cassette.load()[0]
    assert recorded.request["messages"][0]["content"] == "Today is 2026-12-13."


def test_a_function_can_rewrite_the_request(notes):
    store = MemoryStore()
    without = lambda request: {**request, "trace": None}
    asks(notes, store, Mode.RECORD, {"messages": "q", "trace": "1"}, without)
    assert asks(notes, store, Mode.REPLAY, {"messages": "q", "trace": "2"}, without) == "one"


def test_a_function_gets_its_own_copy(notes):
    request = {"messages": "q", "trace": "1"}

    def drop(request: dict) -> dict:
        del request["trace"]
        return request

    asks(notes, MemoryStore(), Mode.RECORD, request, drop)
    assert request == {"messages": "q", "trace": "1"}


def test_anything_else_that_changed_still_drifts(notes):
    store = MemoryStore()
    asks(notes, store, Mode.RECORD, dated(TODAY), ISO_DATES)
    changed = {"model": "m", "messages": [{"role": "system", "content": "Now is 2026-12-14."}]}
    with pytest.raises(FingerprintDrift) as drift:
        asks(notes, store, Mode.REPLAY, changed, ISO_DATES)
    assert "Today is <DATE>." in str(drift.value)
    assert "Now is <DATE>." in str(drift.value)


def test_a_drift_says_what_changed(notes):
    store = MemoryStore()
    asks(notes, store, Mode.RECORD, dated(TODAY))
    with pytest.raises(FingerprintDrift) as drift:
        asks(notes, store, Mode.REPLAY, dated(TOMORROW))
    said = str(drift.value)
    assert "messages[0].content: 'Today is 2026-12-13.' → 'Today is 2026-12-14.'" in said
    assert "add a normalizer" in said


def test_a_drift_does_not_show_a_secret(notes):
    store = MemoryStore()
    secret = "hunter2-hunter2"
    for mode in (Mode.RECORD, Mode.REPLAY):
        recorder = Recorder(store, "t", mode=mode, secrets=[secret])
        request = {"messages": f"log in with {secret} in {mode} mode"}
        if mode is Mode.RECORD:
            recorder.call(request, lambda: notes.read("a"))
            continue
        with pytest.raises(FingerprintDrift) as drift:
            recorder.call(request, lambda: notes.read("a"))
        assert secret not in str(drift.value)
        assert "<REDACTED>" in str(drift.value)


def test_a_long_prompt_is_shown_around_the_change(notes):
    store = MemoryStore()
    asks(notes, store, Mode.RECORD, {"messages": "x " * 500 + "cat" + " y" * 500})
    with pytest.raises(FingerprintDrift) as drift:
        asks(notes, store, Mode.REPLAY, {"messages": "x " * 500 + "dog" + " y" * 500})
    assert "cat" in str(drift.value)
    assert "dog" in str(drift.value)
    assert len(str(drift.value)) < 600


@pytest.mark.parametrize(
    ("preset", "text", "expected"),
    [
        (UUIDS, "id 6f1c0d0e-8a52-4d0b-9a3e-2f1f5e0c7b11!", "id <UUID>!"),
        (UUIDS, "id 6F1C0D0E8A524D0B9A3E2F1F5E0C7B11", "id <UUID>"),
        (UUIDS, "sha 6f1c0d0e8a524d0b9a3e2f1f5e0c7b11ab", "sha 6f1c0d0e8a524d0b9a3e2f1f5e0c7b11ab"),
        (ISO_DATES, "at 2026-12-13T21:01:59.123Z.", "at <DATE>."),
        (ISO_DATES, "at 2026-12-13 21:01:59+00:00", "at <DATE>"),
        (ISO_DATES, "part 2026-12-131", "part 2026-12-131"),
        (PYTEST_TMP, "/tmp/pytest-of-me/pytest-3/test_x0/a.txt", "<TMP>/a.txt"),
        (PYTEST_TMP, "/tmp/pytest-of-me/pytest-3/popen-gw1/test_x0/a", "<TMP>/a"),
        (PYTEST_TMP, r"C:\Users\me\Temp\pytest-of-me\pytest-3\test_x0\a", r"<TMP>\a"),
    ],
)
def test_presets(preset, text, expected):
    assert Normalizers([preset]).value(text) == expected


def test_the_preset_matches_this_tests_own_directory(tmp_path):
    if "pytest-of-" in str(tmp_path):
        assert Normalizers([PYTEST_TMP]).value(str(tmp_path / "a.txt")) in (
            "<TMP>/a.txt",
            "<TMP>\\a.txt",
        )


def test_the_fixture_supplies_them(pytester):
    pytester.makeconftest(
        """
        import pytest
        from llmtivo.normalizers import UUIDS

        @pytest.fixture(scope="session")
        def llmtivo_normalizers():
            return [UUIDS]
        """
    )
    pytester.makepyfile(
        """
        import uuid
        from pathlib import Path

        def test_reads(llmtivo, tmp_path):
            (tmp_path / "a").write_text("one")
            with llmtivo.patch(Path, "read_text", build_request=lambda p, a, k: {"q": f"{uuid.uuid4()}"}):
                assert (tmp_path / "a").read_text() == "one"
        """
    )
    pytester.runpytest("--llmtivo=record").assert_outcomes(passed=1)
    pytester.runpytest("--llmtivo=replay").assert_outcomes(passed=1)
