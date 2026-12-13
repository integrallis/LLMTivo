"""Leaving out of a fingerprint what differs on every run.

A prompt that says what day it is asks a different question tomorrow, and a tape can never answer
it. Naming what varies lets it replay. The tape still stores the request exactly as it was sent;
only the comparison changes.

    @pytest.fixture(scope="session")
    def llmtivo_normalizers():
        return [ISO_DATES, (r"build-\\d+", "<BUILD>"), lambda request: {**request, "extra": None}]
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from typing import Any

#: A pattern and its replacement, applied to every string; or a function from request to request.
Normalizer = tuple[str | re.Pattern[str], str] | Callable[[dict[str, Any]], dict[str, Any]]

#: `6f1c0d0e-8a52-4d0b-9a3e-2f1f5e0c7b11`, with or without the dashes.
UUIDS: Normalizer = (
    re.compile(r"\b[0-9a-f]{8}(-?)[0-9a-f]{4}\1[0-9a-f]{4}\1[0-9a-f]{4}\1[0-9a-f]{12}\b", re.I),
    "<UUID>",
)

#: `2026-12-13`, and `2026-12-13T21:01:59.123Z`.
ISO_DATES: Normalizer = (
    re.compile(
        r"\b\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
        r"(?![\d-])"
    ),
    "<DATE>",
)

#: What pytest's `tmp_path` gives each test, on any platform. The file's own name is kept.
PYTEST_TMP: Normalizer = (
    re.compile(
        r"(?:[A-Za-z]:)?(?:[\\/]+[^\s\"'\\/]+)*[\\/]+pytest-of-[^\\/\s]+[\\/]+pytest-\d+"
        r"(?:[\\/]+popen-gw\d+)?[\\/]+[^\\/\s\"']+"
    ),
    "<TMP>",
)


class Normalizers:
    """Every normalizer of a run, as the two things they can be."""

    def __init__(self, given: Iterable[Normalizer] = ()) -> None:
        given = list(given)
        self._rewrites = [n for n in given if callable(n)]
        self._patterns = [(re.compile(n[0]), n[1]) for n in given if not callable(n)]

    def request(self, request: dict[str, Any]) -> dict[str, Any]:
        """`request` after every function, each of which gets a copy to work on."""
        for rewrite in self._rewrites:
            request = rewrite(dict(request))
        return request

    def value(self, value: Any) -> Any:
        """A JSON-shaped value with every pattern applied to every string in it."""
        if not self._patterns:
            return value
        if isinstance(value, str):
            for pattern, replacement in self._patterns:
                value = pattern.sub(replacement, value)
            return value
        if isinstance(value, dict):
            return {k: self.value(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.value(v) for v in value]
        return value
