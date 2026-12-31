"""Running a test once for each of several models.

The models are listed in one place, the `llmtivo_models` setting, and a test that takes the
`llmtivo_model` fixture runs for each. It is ordinary pytest parametrization: every model has its
own test id, and so its own tape. `--llmtivo-models` runs some of them.

A name is handed to the application as it is written. What it means is between the application and
its provider.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any

#: The fixture, which is also the name of the parameter.
FIXTURE = "llmtivo_model"

#: Longest parameter shown as it is.
_LONG = 60


def chosen(listed: Iterable[str], option: str | None) -> list[str]:
    """The models to run: all that are `listed`, or those the option names, in the listed order.

    Raises `ValueError` for a name that is not listed. Running nothing for it would look like a run
    in which that model did well."""
    models = list(dict.fromkeys(listed))  # twice would be two ids, and two tapes, for one model
    if option is None:
        return models
    wanted = {name.strip() for name in option.split(",") if name.strip()}
    if not wanted:
        raise ValueError("--llmtivo-models names no model")
    if unknown := sorted(wanted - set(models)):
        known = ", ".join(models) or "nothing"
        raise ValueError(
            f"--llmtivo-models: {', '.join(unknown)} not in llmtivo_models, which lists {known}"
        )
    return [model for model in models if model in wanted]


def _names_its_own(marks: Iterable[Any]) -> bool:
    """Whether a test's own `parametrize` gives the fixture its values."""
    for mark in marks:
        names = mark.args[0] if mark.args else mark.kwargs.get("argnames", ())
        if FIXTURE in (names.replace(" ", "").split(",") if isinstance(names, str) else names):
            return True
    return False


def spread(metafunc: Any, models: list[str]) -> None:
    """Run a test that asks for the fixture once per model, unless it names its own."""
    if FIXTURE not in metafunc.fixturenames or not models:
        return  # without models the fixture itself says what is missing
    if not _names_its_own(metafunc.definition.iter_markers("parametrize")):
        metafunc.parametrize(FIXTURE, models, ids=models, indirect=True)


def model_of(item: Any) -> str | None:
    """The model a collected test runs for, or None when it is not one of these."""
    spec = getattr(item, "callspec", None)
    return str(spec.params[FIXTURE]) if spec is not None and FIXTURE in spec.params else None


class _Values:
    """Names for the parameters of tests: what pytest would show, or a number if that says little."""

    def __init__(self) -> None:
        self._seen: dict[tuple[str, str], list[Any]] = {}

    def name(self, test: str, parameter: str, value: Any) -> str:
        """The same name for the same value, wherever in a test it is used."""
        plain = value is None or isinstance(value, (str, int, float, bool))
        if plain and len(str(value)) <= _LONG:
            return str(value)
        seen = self._seen.setdefault((test, parameter), [])
        for n, other in enumerate(seen):
            if other is value or (plain and type(other) is type(value) and other == value):
                return f"{parameter}{n}"
        seen.append(value)
        return f"{parameter}{len(seen) - 1}"


def _others(item: Any, test: str, values: _Values) -> str:
    """The parameters of a test other than the model, as text."""
    spec = item.callspec
    if len(spec.params) == 1:
        return ""
    first = str(spec.params[FIXTURE]).encode("unicode_escape").decode("ascii") + "-"
    ours = not _names_its_own(item.iter_markers("parametrize"))
    # `spread` uses the model as the id. When it also comes first the rest is the test's own ids,
    # in every other case it cannot be told where in the id the model is, if it is there
    if ours and next(iter(spec.params)) == FIXTURE and spec.id.startswith(first):
        return str(spec.id.removeprefix(first))
    return "-".join(values.name(test, k, v) for k, v in spec.params.items() if k != FIXTURE)


def rows(items: Iterable[Any]) -> Iterator[tuple[Any, str]]:
    """Each test that runs per model, with its name apart from the model."""
    values = _Values()
    times: dict[tuple[str, str], int] = {}
    for item in items:
        if (model := model_of(item)) is None:
            continue
        test = f"{item.parent.nodeid}::{getattr(item, 'originalname', None) or item.name}"
        others = _others(item, test, values)
        name = f"{test}[{others}]" if others else test
        # parameters that look the same: each model has them in the same order
        n = times[name, model] = times.get((name, model), 0) + 1
        yield item, name if n == 1 else f"{name}#{n}"
