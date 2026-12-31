"""What a test run replayed, recorded, left unplayed, and how many tokens that stood for."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any

from llmtivo.usage import tokens

if TYPE_CHECKING:
    from llmtivo.recorder import Recorder

#: Model -> dollars per million tokens, in and out.
Prices = Mapping[str, tuple[float, float]]


def parse_prices(lines: Iterable[str]) -> dict[str, tuple[float, float]]:
    """`gpt-4o-mini = 0.15 / 0.60`, one per line."""
    prices = {}
    for line in lines:
        model, _, price = line.partition("=")
        into, _, out = price.partition("/")
        try:
            prices[model.strip()] = float(into), float(out)
        except ValueError:
            raise ValueError(
                f"llmtivo_prices: {line!r} is not `model = input / output`, in dollars per million "
                f"tokens"
            ) from None
    return prices


def _short(count: int) -> str:
    if count < 1000:
        return str(count)
    return f"{count / 1000:.1f}k" if count < 100_000 else f"{count / 1000:,.0f}k"


def _few(names: list[str]) -> str:
    return ", ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")


@dataclass
class Report:
    """Totals over a run. Plain data, because `pytest-xdist` sends it between processes."""

    replayed: int = 0
    recorded: int = 0
    drifted: int = 0
    #: Test -> how many recordings it did not reach.
    unplayed: dict[str, int] = field(default_factory=dict)
    #: Failed test whose recording was kept -> whether that replaced a tape.
    kept: dict[str, bool] = field(default_factory=dict)
    #: "model was served by one release, now another" -> the tests that saw it.
    moved: dict[str, list[str]] = field(default_factory=dict)
    #: Model -> tokens in and out.
    tokens: dict[str, list[int]] = field(default_factory=dict)

    def add(self, test: str, recorder: Recorder, *, passed: bool) -> None:
        """Count one finished test. One that failed stopped early, so what it did not reach says
        nothing."""
        self.replayed += recorder.stats.replayed
        self.recorded += recorder.stats.recorded
        self.drifted += recorder.stats.drifted
        if passed and recorder.unplayed:
            self.unplayed[test] = recorder.unplayed
        if recorder.stats.total:
            for item in recorder.cassette.load():
                self._spend(item.model, *tokens(item.response))

    def add_moved(self, test: str, changes: Iterable[tuple[str, str, str]]) -> None:
        """Note the models that another release answered for than last time."""
        for model, before, now in changes:
            said = f"{model} was served by {before}, now {now}"
            self.moved.setdefault(said, []).append(test)

    def _spend(self, model: str, into: int, out: int) -> None:
        if into or out:
            spent = self.tokens.setdefault(model or "unnamed", [0, 0])
            spent[0] += into
            spent[1] += out

    def merge(self, other: dict[str, Any]) -> None:
        """Add another process's totals, as [data][llmtivo.reporting.Report.data] gave them."""
        theirs = Report(**other)
        self.replayed += theirs.replayed
        self.recorded += theirs.recorded
        self.drifted += theirs.drifted
        self.unplayed |= theirs.unplayed
        self.kept |= theirs.kept
        for said, tests in theirs.moved.items():
            self.moved.setdefault(said, []).extend(tests)
        for model, spent in theirs.tokens.items():
            self._spend(model, *spent)

    def data(self) -> dict[str, Any]:
        """This, as simple types."""
        return asdict(self)

    def headline(self) -> str:
        """The run in one line."""
        parts = [f"{self.replayed} replayed", f"{self.recorded} recorded"]
        if self.drifted:
            parts.append(f"{self.drifted} drifted")
        if self.unplayed:
            tests = "test" if len(self.unplayed) == 1 else "tests"
            parts.append(f"{len(self.unplayed)} {tests} with unplayed recordings")
        return ", ".join(parts)

    def details(self, prices: Prices) -> list[str]:
        """What there is to say beyond that."""
        lines = [f"  {test}: {count} unplayed" for test, count in sorted(self.unplayed.items())]
        lines += [
            f"  {test}: failed, recording kept" + (", replacing its tape" if replaced else "")
            for test, replaced in sorted(self.kept.items())
        ]
        # by change, not by test: re-recording a whole suite would say the same thing every time
        lines += [f"{said}: {_few(sorted(tests))}" for said, tests in sorted(self.moved.items())]
        if not self.tokens:
            return lines
        into, out = (sum(spent[side] for spent in self.tokens.values()) for side in (0, 1))
        lines.append(
            f"tokens on tape: {_short(into)} in / {_short(out)} out ({_few(sorted(self.tokens))})"
        )
        if prices:
            known = [m for m in self.tokens if m in prices]
            cost = sum(
                count * price / 1e6
                for model in known
                for count, price in zip(self.tokens[model], prices[model], strict=True)
            )
            missing = sorted(set(self.tokens) - set(known))
            lines.append(f"worth ${cost:,.4f}" + (f", without {_few(missing)}" if missing else ""))
        return lines
