"""How many tokens a recorded answer says it used, whichever provider said it."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

#: What providers call tokens in, and tokens out.
_IN = frozenset(
    {"input_tokens", "prompt_tokens", "inputTokens", "promptTokenCount", "prompt_token_count"}
    | {"prompt_eval_count"}
)
_OUT = frozenset(
    {"output_tokens", "completion_tokens", "outputTokens", "candidatesTokenCount", "eval_count"}
    | {"candidates_token_count"}
)


def _counts(value: Any) -> Iterator[tuple[int, int]]:
    """Every (in, out) pair at any depth."""
    if isinstance(value, dict):
        found = [
            next((v for k, v in value.items() if k in names and type(v) is int), 0)
            for names in (_IN, _OUT)
        ]
        if any(found):
            yield found[0], found[1]
        value = list(value.values())
    if isinstance(value, list):
        for item in value:
            yield from _counts(item)


def tokens(response: Any) -> tuple[int, int]:
    """Tokens in and out, for one recorded answer.

    The largest of each that is mentioned: a stream reports a running total, or its input at the
    start and its output at the end, and a framework repeats what its provider said."""
    pairs = list(_counts(response))
    return max((p[0] for p in pairs), default=0), max((p[1] for p in pairs), default=0)
