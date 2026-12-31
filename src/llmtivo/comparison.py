"""How the models of a run compare: tests down, models across.

A column is the model the TEST ran for, from the `llmtivo_model` fixture. Everything the test called
counts towards it, a judge or an embedding model included: that is what using this model took.

Whether a test passed is for the test to say. What is told apart here is a model that got it wrong
and a tape that cannot say, because it is missing or answers another question. Those count neither
as passed nor as failed, and nothing on them is added up.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from llmtivo.matrix import FIXTURE
from llmtivo.modes import CassetteMiss, FingerprintDrift
from llmtivo.served import differs, served
from llmtivo.usage import tokens

if TYPE_CHECKING:
    from llmtivo.cassette import Interaction
    from llmtivo.recorder import Recorder
    from llmtivo.reporting import Prices

PASS, FAIL, ERROR = "pass", "FAIL", "error"
SKIP, XFAIL = "skipped", "xfail"
MISSING, STALE = "no tape", "stale tape"

#: Outcomes that say something about the model.
_JUDGED = (PASS, FAIL, ERROR, XFAIL)


@dataclass
class Cell:
    """One test, for one model. Plain data, because `pytest-xdist` sends it between processes."""

    outcome: str = ""
    #: Every model called -> tokens in and out.
    tokens: dict[str, list[int]] = field(default_factory=dict)
    latency_ms: float = 0.0
    #: The releases that answered for the model compared, where that says more than its name.
    releases: list[str] = field(default_factory=list)

    @property
    def judged(self) -> bool:
        """Whether this says how the model did."""
        return self.outcome in _JUDGED

    def cost(self, prices: Prices) -> float | None:
        """In dollars. None when a model that was used has no price."""
        if not self.tokens or not self.tokens.keys() <= prices.keys():
            return None
        return sum(
            count * price / 1e6
            for model, used in self.tokens.items()
            for count, price in zip(used, prices[model], strict=True)
        )


def measured(model: str, items: Iterable[Interaction]) -> Cell:
    """What a tape says about one test."""
    cell = Cell()
    releases = set()
    for item in items:
        if not item.model:
            continue  # a tool, whose time is not the model's
        cell.latency_ms += item.latency_ms
        if any(used := tokens(item.response)):
            total = cell.tokens.setdefault(item.model, [0, 0])
            total[0] += used[0]
            total[1] += used[1]
        name = served(item.response)
        # an application may drop the provider's prefix before it calls
        if f"/{model}".endswith(f"/{item.model}") and differs(model, name):
            releases.add(name)
    cell.releases = sorted(releases)
    return cell


def outcome_of(reports: Sequence[Any], recorder: Recorder | None) -> str:
    """How a test ended, from its reports in order: setup, call if it got that far, teardown."""
    refused = (
        [v for v in recorder.violations if isinstance(v, (CassetteMiss, FingerprintDrift))]
        if recorder
        else []
    )
    bad = next((r for r in reports if not r.passed), None)
    if bad is None:
        return PASS
    if refused and recorder is not None:
        return STALE if recorder.cassette.exists() else MISSING
    if bad.skipped:
        return XFAIL if hasattr(bad, "wasxfail") else SKIP
    return FAIL if bad.when == "call" else ERROR


def row_of(item: Any) -> tuple[str, str] | None:
    """(test id without the model, model) for a test that runs per model."""
    spec = getattr(item, "callspec", None)
    if spec is None or FIXTURE not in spec.params:
        return None
    model = str(spec.params[FIXTURE])
    base = item.nodeid.removesuffix(f"[{spec.id}]")
    name = re.escape(model.encode("unicode_escape").decode("ascii"))
    # the plugin puts it first; a test that names its own models may not
    rest = re.sub(rf"^{name}(-|$)|-{name}(?=-|$)", "", spec.id, count=1)
    return (f"{base}[{rest}]" if rest else base), model


class Comparison:
    """Every cell of a run."""

    def __init__(self) -> None:
        #: Test -> model -> cell.
        self.rows: dict[str, dict[str, Cell]] = {}

    def add(self, test: str, model: str, cell: Cell) -> None:
        """Fill in one cell."""
        self.rows.setdefault(test, {})[model] = cell

    def data(self) -> dict[str, Any]:
        """This, as simple types."""
        return {t: {m: asdict(c) for m, c in cells.items()} for t, cells in self.rows.items()}

    def merge(self, other: dict[str, Any]) -> None:
        """Add another process's cells, as `data` gave them."""
        for test, cells in other.items():
            for model, cell in cells.items():
                self.add(test, model, Cell(**cell))

    def models(self, listed: Sequence[str]) -> list[str]:
        """The columns: in the order of the setting, then any that tests named themselves."""
        seen = {model for cells in self.rows.values() for model in cells}
        return [m for m in listed if m in seen] + sorted(seen - set(listed))

    def _judged(self, model: str) -> dict[str, Cell]:
        cells = ((test, row.get(model)) for test, row in self.rows.items())
        return {test: cell for test, cell in cells if cell is not None and cell.judged}

    def total(self, model: str, prices: Prices) -> dict[str, Any]:
        """One column added up."""
        cells = self._judged(model).values()
        used = [cell for cell in cells if cell.tokens]
        costs = [cell.cost(prices) for cell in used]
        known = [cost for cost in costs if cost is not None]
        return {
            "passed": sum(cell.outcome == PASS for cell in cells),
            "judged": len(cells),
            "tokens_in": sum(n for cell in used for n, _ in cell.tokens.values()),
            "tokens_out": sum(n for cell in used for _, n in cell.tokens.values()),
            # part of a cost would look like a low one
            "cost": sum(known) if known and len(known) == len(costs) else None,
            "recorded_latency_ms": round(sum(cell.latency_ms for cell in cells), 1),
            "releases": sorted({name for cell in cells for name in cell.releases}),
        }

    def uneven(self, models: Sequence[str]) -> bool:
        """Whether the totals of different models are over different tests."""
        return len({frozenset(self._judged(model)) for model in models}) > 1

    def as_json(self, listed: Sequence[str], prices: Prices) -> dict[str, Any]:
        """Everything the table is made of."""
        models = self.models(listed)
        return {
            "models": models,
            "tests": {
                test: {
                    model: {
                        "outcome": cell.outcome,
                        "tokens": cell.tokens,
                        "cost": cell.cost(prices),
                        "recorded_latency_ms": round(cell.latency_ms, 1),
                        "releases": cell.releases,
                    }
                    for model, cell in sorted(cells.items())
                }
                for test, cells in sorted(self.rows.items())
            },
            "totals": {model: self.total(model, prices) for model in models},
            "same_tests": not self.uneven(models),
        }

    def table(self, listed: Sequence[str], prices: Prices) -> list[str]:
        """The report, as lines of text."""
        if not (models := self.models(listed)):
            return [f"nothing to compare: no test that ran uses {FIXTURE}"]
        rows = [["", *models]]
        for test, cells in sorted(self.rows.items()):
            rows.append([test, *(cells[m].outcome if m in cells else "-" for m in models)])
        totals = [self.total(model, prices) for model in models]
        rows.append(["passed", *(f"{t['passed']}/{t['judged']}" for t in totals)])
        rows.append(["tokens in / out", *(_tokens(t) for t in totals)])
        if prices:
            rows.append(["cost", *(_cost(t["cost"]) for t in totals)])
        rows.append(
            ["latency (as recorded)", *(f"{t['recorded_latency_ms'] / 1000:.1f}s" for t in totals)]
        )
        if any(t["releases"] for t in totals):
            rows.append(["served by", *(", ".join(t["releases"]) or "-" for t in totals)])
        widths = [max(len(row[n]) for row in rows) for n in range(len(rows[0]))]
        lines = [
            "  ".join(text.ljust(width) for text, width in zip(row, widths, strict=True)).rstrip()
            for row in rows
        ]
        if self.uneven(models):
            lines.append(
                "The totals are not over the same tests: not every model has a result for each."
            )
        return lines


def _tokens(total: dict[str, Any]) -> str:
    return f"{total['tokens_in']:,} / {total['tokens_out']:,}"


def _cost(cost: float | None) -> str:
    return "unknown" if cost is None else f"${cost:,.4f}"
