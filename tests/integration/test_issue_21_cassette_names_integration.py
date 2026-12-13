"""Parametrised tests recorded through the plugin must each replay their own tape."""

from __future__ import annotations

import litellm
import pytest

from llmtivo.litellm import patched_litellm

from .conftest import requires

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("phrase", ["a/b", "a b"])
def test_parametrised_tests_do_not_share_a_tape(llmtivo, recording, phrase):
    if recording:
        requires("OPENAI_API_KEY")

    with patched_litellm(llmtivo.recorder):
        answer = litellm.completion(
            model="openai/gpt-4o-mini",
            messages=[{"role": "user", "content": f"Repeat exactly, nothing else: {phrase}"}],
            max_tokens=16,
            temperature=0,
        )
    assert phrase in answer.choices[0].message.content
