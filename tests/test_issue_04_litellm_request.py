"""A LiteLLM request must carry what was asked, however the arguments were spelled."""

from __future__ import annotations

from llmtivo import fingerprint
from llmtivo.litellm import litellm_request


def test_different_embedding_input_is_a_different_question():
    cat = litellm_request(None, (), {"model": "e", "input": ["cat"]})
    dog = litellm_request(None, (), {"model": "e", "input": ["dog"]})
    assert fingerprint(cat) != fingerprint(dog)


def test_positional_arguments_fingerprint_like_keywords():
    messages = [{"role": "user", "content": "hi"}]
    positional = litellm_request(None, ("gpt-4o", messages), {})
    keyword = litellm_request(None, (), {"model": "gpt-4o", "messages": messages})
    assert fingerprint(positional) == fingerprint(keyword)
