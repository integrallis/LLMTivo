"""Running a test once for each of several models.

The models are listed in one place, the `llmtivo_models` setting, and a test that takes the
`llmtivo_model` fixture runs for each. It is ordinary pytest parametrization: every model has its
own test id, and so its own tape. `--llmtivo-models` runs some of them.

A name is handed to the application as it is written. What it means is between the application and
its provider.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

#: The fixture, which is also the name of the parameter.
FIXTURE = "llmtivo_model"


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


def spread(metafunc: Any, models: list[str]) -> None:
    """Run a test that asks for the fixture once per model, unless it names its own."""
    if FIXTURE not in metafunc.fixturenames or not models:
        return  # without models the fixture itself says what is missing
    for mark in metafunc.definition.iter_markers("parametrize"):
        names = mark.args[0] if mark.args else mark.kwargs.get("argnames", ())
        if FIXTURE in (names.replace(" ", "").split(",") if isinstance(names, str) else names):
            return
    metafunc.parametrize(FIXTURE, models, ids=models, indirect=True)
