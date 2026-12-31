"""Finding tapes whose test no longer exists.

Only pytest knows which tests there are, so this runs inside it, after collecting and instead of
running anything. It is only right about a COMPLETE collection: asked about one file, every tape of
the others would look abandoned. So it refuses when anything narrowed the collection or broke it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from llmtivo.cassette import names_of
from llmtivo.items import test_id_of
from llmtivo.store import FileStore

if TYPE_CHECKING:
    from collections.abc import Iterable


def abandoned(store: FileStore, test_ids: Iterable[str]) -> list[str]:
    """The tapes in `store` that none of these tests would read."""
    wanted: set[str] = set()
    for test_id in test_ids:
        name, former = names_of(test_id)
        wanted.add(name if store.exists(name) else former)
    return [name for name in store.names() if name not in wanted]


class Pruner:
    """Replaces the test run when `--llmtivo-prune` is given."""

    def __init__(self, config: pytest.Config) -> None:
        self._config = config
        self._delete = config.getoption("--llmtivo-prune") == "delete"
        self._deselected = 0
        self._lines: list[str] = []

    def pytest_deselected(self, items: list[Any]) -> None:
        """`-k`, `-m`, `--lf` and the like all end up here."""
        self._deselected += len(items)

    def _narrowed(self, session: pytest.Session) -> str | None:
        """Why this collection does not say which tests exist, if it does not."""
        if session.testsfailed:
            return "some tests could not be collected"
        if self._deselected:
            return f"{self._deselected} test(s) were deselected"
        if self._config.getoption("--llmtivo-models") is not None:
            return "--llmtivo-models left some models out"
        for option in ("ignore", "ignore_glob", "deselect"):
            if self._config.getoption(option, None):
                return f"--{option.replace('_', '-')} left some tests out"
        if self._config.args_source is pytest.Config.ArgsSource.ARGS:
            return "only some paths were collected; run it without any"
        return None

    @pytest.hookimpl(tryfirst=True)
    def pytest_runtestloop(self, session: pytest.Session) -> bool:
        """Say what is abandoned, and run nothing."""
        if why := self._narrowed(session):
            raise pytest.UsageError(f"llmtivo cannot tell which tapes are abandoned: {why}")
        store = FileStore(str(self._config.getoption("--llmtivo-dir")))
        names = abandoned(store, (test_id_of(item) for item in session.items))
        for name in names:
            self._lines.append(f"{'deleted' if self._delete else 'abandoned'}: {name}")
            if self._delete:
                store.delete(name)
        if names and not self._delete:
            self._lines.append("Nothing was deleted. Add =delete to do that.")
        self._lines = self._lines or ["Every tape belongs to a test."]
        return True

    def pytest_terminal_summary(self, terminalreporter: Any) -> None:
        """Print what was found."""
        for line in self._lines:
            terminalreporter.write_line(line)
