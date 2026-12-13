"""An application's `except Exception` must not turn a cassette miss into a pass."""

from __future__ import annotations

pytest_plugins = ["pytester"]

TEST = """
from pathlib import Path

class Notes:
    def read(self, path): return Path(path).read_text()

def test_one(llmtivo):
    with llmtivo.patch(Notes, "read"):
        try:
            answer = Notes().read("note.txt")
        except Exception:
            answer = "fallback"
    assert answer
"""


def test_a_swallowed_miss_still_fails_the_test(pytester):
    pytester.makepyfile(test_m=TEST)
    pytester.maketxtfile(note="hello")
    result = pytester.runpytest("-q", "--llmtivo=replay")
    assert result.ret != 0, "a test with no tape at all passed in REPLAY"
    result.stdout.fnmatch_lines(["*no recording*"])
