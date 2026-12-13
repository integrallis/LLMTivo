"""#31: the tapes of this suite, which are real, are readable and hold no secrets."""

from __future__ import annotations

import pytest

from llmtivo.cli import main

from .conftest import CASSETTES, replay_of, requires
from .test_issue_26_http_seam_integration import PONG, openai_chat_stream

TAPES = sorted(CASSETTES.glob("*.jsonl.zst"))


@pytest.mark.parametrize(
    "tape", TAPES, ids=lambda tape: tape.name.split("-")[-1][:8] + tape.name[-40:-20]
)
def test_every_committed_tape_can_be_shown(tape, capsys):
    assert main(["show", str(tape)]) == 0
    shown = capsys.readouterr().out
    assert shown.startswith("#1 ")
    assert "\n  < " in shown
    assert "__llmtivo" not in shown


def test_no_committed_tape_holds_a_secret(capsys):
    assert main(["scan", str(CASSETTES)]) == 0, capsys.readouterr().out


def test_a_real_stream_reads_as_what_was_said(llmtivo, recording, capsys):
    if recording:
        requires("OPENAI_API_KEY")
    with llmtivo.http():
        openai_chat_stream()
    from llmtivo.transcript import transcript

    shown = transcript(replay_of(llmtivo).cassette.load())
    assert f"> user: {PONG[0]['content']}" in shown
    assert "\n  < PONG" in shown
