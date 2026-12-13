"""`record-new` on an existing tape IS a replay, so the network guard must be on."""

from __future__ import annotations

pytest_plugins = ["pytester"]

TEST = """
import socket
from pathlib import Path

class Notes:
    def read(self, path): return Path(path).read_text()

def test_one(llmtivo):
    with llmtivo.patch(Notes, "read"):
        assert Notes().read("note.txt") == "hello"
    if llmtivo.mode.value == "replay":
        assert socket.socket.connect.__name__ == "network_guard"
"""


def test_the_guard_follows_the_effective_mode(pytester):
    pytester.makepyfile(test_m=TEST)
    pytester.maketxtfile(note="hello")
    pytester.runpytest("-q", "--llmtivo=record-new").assert_outcomes(passed=1)
    pytester.runpytest("-q", "--llmtivo=record-new").assert_outcomes(passed=1)
