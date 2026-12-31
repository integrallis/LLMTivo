"""What this library needs to know about a pytest test."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pytest


def test_id_of(item: pytest.Item) -> str:
    """The id a test has however it is run.

    Not `nodeid`: `pytest-xdist` adds the group to that under `--dist=loadgroup`, and a tape named
    after it is not found by any other run. This is how pytest makes the id in the first place."""
    parent: Any = item.parent
    return f"{parent.nodeid}::{item.name}"


def allows(item: pytest.Item, what: str) -> bool:
    """Whether the test's `llmtivo` marker permits something."""
    marker = item.get_closest_marker("llmtivo")
    return marker is not None and bool(marker.kwargs.get(what, False))
