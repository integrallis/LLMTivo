"""Filling in the comparison of models while pytest runs, and showing it.

Only registered when a comparison was asked for. What it is made of is in [llmtivo.comparison].
"""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from llmtivo.comparison import Cell, Comparison, as_json, measured, outcome_of, table
from llmtivo.items import allows
from llmtivo.matrix import FIXTURE, model_of, rows
from llmtivo.plugin import RECORDER_KEY

if TYPE_CHECKING:
    from llmtivo.recorder import Recorder
    from llmtivo.reporting import Prices

#: Where a worker of `pytest-xdist` puts its part.
_OUTPUT = "llmtivo_comparison"

# in the stash and not in dictionaries of tests: a test's hash is made from its id, which
# `pytest-xdist` changes after collection
_ROW = pytest.StashKey[str]()
_CELL = pytest.StashKey[tuple[Cell, "Recorder | None"]]()


def _measure(item: pytest.Item) -> None:
    recorder = item.stash.get(RECORDER_KEY, None)
    used = []
    if recorder is not None:
        recorder.settle()
        # with llmtivo off there may be an old tape, which this run has nothing to do with
        used = recorder.cassette.load() if recorder.stats.total else []
    item.stash[_CELL] = measured(str(model_of(item)), used), recorder


def _outcome(item: pytest.Item, teardown: Any, recorder: Recorder | None) -> str:
    ran = [getattr(item, "rep_setup", None), getattr(item, "rep_call", None), teardown]
    reports = [report for report in ran if report is not None]
    if recorder is None:
        return outcome_of(reports, (), on_tape=False)
    # a test that means to provoke a miss does not fail because of it
    refused = () if allows(item, "allow_violations") else recorder.violations
    return outcome_of(reports, refused, on_tape=recorder.cassette.exists())


class Comparer:
    """The part of the plugin behind `--llmtivo-compare` and `--llmtivo-compare-json`."""

    def __init__(self, config: pytest.Config, models: list[str], prices: Prices) -> None:
        self._show = bool(config.getoption("--llmtivo-compare"))
        file = config.getoption("--llmtivo-compare-json")
        self._file = Path(str(file)) if file else None
        if self._file is not None and self._file.is_dir():
            raise pytest.UsageError(f"--llmtivo-compare-json: {file} is a directory")
        self._models = models
        self._prices = prices
        self._comparison = Comparison()

    @pytest.hookimpl(tryfirst=True)
    def pytest_collection_modifyitems(self, items: list[pytest.Item]) -> None:
        """Name the rows, before anything is deselected, so that they are always called the same."""
        for item, name in rows(items):
            item.stash[_ROW] = name

    @pytest.hookimpl(wrapper=True, trylast=True)
    def pytest_runtest_teardown(self, item: pytest.Item) -> Generator[None, None, None]:
        """Read what a test used when its fixtures are done, and its recording is still there."""
        try:
            yield
        finally:
            if _ROW in item.stash:
                _measure(item)

    @pytest.hookimpl(wrapper=True)
    def pytest_runtest_makereport(self, item: pytest.Item, call: Any) -> Generator[None, Any, Any]:
        """Fill in a cell, once the test's teardown has been reported too."""
        report = yield
        if call.when == "teardown" and _CELL in item.stash:
            cell, recorder = item.stash[_CELL]
            cell.outcome = _outcome(item, report, recorder)
            self._comparison.add(item.stash[_ROW], str(model_of(item)), cell)
        return report

    def pytest_sessionfinish(self, session: pytest.Session) -> None:
        """Under `pytest-xdist`, send this process's cells to the one that prints them."""
        output = getattr(session.config, "workeroutput", None)
        if output is not None:
            output[_OUTPUT] = self._comparison.data()

    @pytest.hookimpl(optionalhook=True)
    def pytest_testnodedown(self, node: Any) -> None:
        """Add the cells of a finished worker."""
        self._comparison.merge(getattr(node, "workeroutput", {}).get(_OUTPUT, {}))

    @pytest.hookimpl(trylast=True)
    def pytest_terminal_summary(self, terminalreporter: Any) -> None:
        """Print the comparison and write it, whichever was asked for."""
        say = terminalreporter.write_line
        if not self._comparison.rows:  # or only collected: no reason to lose an old file
            say(f"nothing to compare: no test that ran uses {FIXTURE}")
            return
        if self._show:
            terminalreporter.write_sep("-", "llmtivo: models compared")
            for line in table(self._comparison, self._models, self._prices):
                say(line)
        if self._file is not None:
            data = as_json(self._comparison, self._models, self._prices)
            self._file.parent.mkdir(parents=True, exist_ok=True)
            text = json.dumps(data, indent=2, ensure_ascii=False)
            self._file.write_text(text + "\n", encoding="utf-8")
            say(f"comparison written to {self._file}")
