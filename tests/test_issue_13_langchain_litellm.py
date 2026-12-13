"""Having `langchain_litellm` installed must not switch off the module-level seam."""

from __future__ import annotations

import pytest

from llmtivo.litellm import _targets

litellm = pytest.importorskip("litellm")
pytest.importorskip("langchain_litellm")


def test_both_layers_are_patched_when_both_are_installed():
    from langchain_litellm import ChatLiteLLM

    covered = {(target[0], target[1]) for target in _targets()}
    assert (litellm, "completion") in covered
    assert (litellm, "acompletion") in covered
    assert (ChatLiteLLM, "invoke") in covered
