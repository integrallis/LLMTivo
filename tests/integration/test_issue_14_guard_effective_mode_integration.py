"""A real OpenAI client that goes around the seam must be stopped in a replayed `record-new` run."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.integration
pytest_plugins = ["pytester"]

TEST = """
import openai
import pytest
from pathlib import Path
from llmtivo.guard import NetworkBlocked

class Notes:
    def read(self, path): return Path(path).read_text()

@pytest.mark.llmtivo(allow_violations=True)  # the blocked call is the point
def test_one(llmtivo):
    with llmtivo.patch(Notes, "read"):
        Notes().read("note.txt")
    if llmtivo.mode.value != "replay":
        return
    with pytest.raises(Exception) as caught:
        openai.OpenAI(api_key="not-a-key", max_retries=0).models.list()
    error, chain = caught.value, []
    while error is not None:
        chain.append(type(error))
        error = error.__cause__ or error.__context__
    assert NetworkBlocked in chain, chain
"""


def test_an_unpatched_sdk_is_blocked_in_a_replayed_record_new_run(pytester):
    pytester.makepyfile(test_m=TEST)
    pytester.maketxtfile(note="hello")
    pytester.runpytest("-q", "--llmtivo=record-new").assert_outcomes(passed=1)
    pytester.runpytest("-q", "--llmtivo=record-new").assert_outcomes(passed=1)
