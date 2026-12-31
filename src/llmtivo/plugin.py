"""The pytest plugin — a per-test recorder, and a mode you set once for the whole run.

    # conftest.py
    pytest_plugins = ["llmtivo.plugin"]

    def test_the_build(llmtivo):
        with llmtivo.langchain():
            assert build() == expected

    $ pytest                        # replay (the default — CI-safe, costs nothing)
    $ pytest --llmtivo=record-new    # record only the tests with no tape yet
    $ pytest --llmtivo=record        # re-record everything. costs money.

## The default is REPLAY, deliberately

The convenient default would be `replay-or-record`: silently call the real model whenever a tape is
missing. That is how a suite starts billing an API without anyone noticing, and how a "green" run
stops being reproducible. Replay refuses instead, and names the test to re-record. Spending money is
something you ask for.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Callable, Generator, Iterable, Iterator
from contextlib import AbstractContextManager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest

from llmtivo.codec import AUTO, Codec
from llmtivo.comparison import Cell, Comparison, measured, outcome_of
from llmtivo.guard import NetworkBlocked, blocked_network
from llmtivo.intercept import RequestBuilder, default_request, patched, patched_all
from llmtivo.matrix import chosen, model_of, rows, spread
from llmtivo.modes import Mode
from llmtivo.recorder import Recorder
from llmtivo.reporting import Prices, Report, parse_prices
from llmtivo.store import CassetteStore, FileStore

if TYPE_CHECKING:
    from llmtivo.normalizers import Normalizer

_MODE_KEY = pytest.StashKey[Mode]()
_RECORDER_KEY = pytest.StashKey[Recorder]()
_REPORT_KEY = pytest.StashKey[Report]()
_PRICES_KEY = pytest.StashKey[Prices]()
_MODELS_KEY = pytest.StashKey[list[str]]()
_COMPARISON_KEY = pytest.StashKey[Comparison]()
_ROW_KEY = pytest.StashKey[str]()
_CELL_KEY = pytest.StashKey[Cell]()


def pytest_addoption(parser: pytest.Parser) -> None:
    group = parser.getgroup("llmtivo", "record and replay real LLM calls")
    group.addoption(
        "--llmtivo",
        action="store",
        default="replay",
        choices=[m.value.replace("_", "-") for m in Mode],
        help="replay (default, free) | record-new | record | replay-or-record | off",
    )
    group.addoption(
        "--llmtivo-allowed-hosts",
        action="store",
        default="",
        help="comma-separated hosts reachable while replaying (loopback always is)",
    )
    group.addoption(
        "--llmtivo-dir",
        action="store",
        default="tests/cassettes",
        help="where cassettes live (default: tests/cassettes)",
    )
    group.addoption(
        "--llmtivo-keep-failed",
        action="store",
        choices=["missing", "overwrite"],
        help="keep what a FAILED test recorded: only if it has no tape (missing), or in place of "
        "the one it has (overwrite). Default: discard it",
    )
    group.addoption(
        "--llmtivo-strict",
        action="store_true",
        default=False,
        help="fail a test that passes without reaching everything on its tape",
    )
    group.addoption(
        "--llmtivo-models",
        action="store",
        help="comma-separated: run `llmtivo_model` tests only for these of the llmtivo_models",
    )
    group.addoption(
        "--llmtivo-compare",
        action="store_true",
        default=False,
        help="print how the models of `llmtivo_model` tests compare: results, tokens, cost, latency",
    )
    group.addoption(
        "--llmtivo-compare-json",
        action="store",
        metavar="FILE",
        help="write that comparison to FILE as JSON",
    )
    group.addoption(
        "--llmtivo-prune",
        action="store",
        nargs="?",
        const="list",
        choices=["list", "delete"],
        help="instead of running tests, list (or delete) the tapes that belong to none of them",
    )
    parser.addini("llmtivo_strict", "the default for --llmtivo-strict", type="bool", default=False)
    parser.addini(
        "llmtivo_models",
        "the models that tests using the `llmtivo_model` fixture run for, one per line",
        type="linelist",
    )
    parser.addini(
        "llmtivo_prices",
        "dollars per million tokens, one `model = input / output` per line, to report cost",
        type="linelist",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.stash[_MODE_KEY] = Mode(str(config.getoption("--llmtivo")).replace("-", "_"))
    config.stash[_REPORT_KEY] = Report()
    file = config.getoption("--llmtivo-compare-json")
    if file and Path(str(file)).is_dir():
        raise pytest.UsageError(f"--llmtivo-compare-json: {file} is a directory")
    if config.getoption("--llmtivo-compare") or file:
        config.stash[_COMPARISON_KEY] = Comparison()
    try:
        config.stash[_PRICES_KEY] = parse_prices(config.getini("llmtivo_prices"))
        config.stash[_MODELS_KEY] = chosen(
            config.getini("llmtivo_models"), config.getoption("--llmtivo-models")
        )
    except ValueError as error:
        raise pytest.UsageError(str(error)) from None
    config.addinivalue_line(
        "markers",
        "llmtivo(mode, allow_violations=False, allow_unplayed=False): override the LLMTivo mode "
        "for one test; allow_violations lets a test that EXPECTS a miss, a drift or a blocked call "
        "pass; allow_unplayed exempts one from --llmtivo-strict",
    )
    if config.getoption("--llmtivo-prune"):
        from llmtivo.pruning import Pruner

        config.pluginmanager.register(Pruner(config), "llmtivo-pruner")


def pytest_generate_tests(metafunc: pytest.Metafunc) -> None:
    """One test per model, for those that use `llmtivo_model`."""
    spread(metafunc, metafunc.config.stash[_MODELS_KEY])


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Name the rows of a comparison, and leave out the models that were not selected."""
    if _COMPARISON_KEY in config.stash:  # before anything is deselected, for the same names
        for item, name in rows(items):
            item.stash[_ROW_KEY] = name
    if config.getoption("--llmtivo-models") is None:
        return
    # a test may name its own models, and running those would cost what was not asked for
    allowed = (None, *config.stash[_MODELS_KEY])
    if others := [item for item in items if model_of(item) not in allowed]:
        config.hook.pytest_deselected(items=others)
        items[:] = [item for item in items if model_of(item) in allowed]


class LLMTivo:
    """The per-test handle the `llmtivo` fixture yields."""

    def __init__(self, recorder: Recorder) -> None:
        self.recorder = recorder

    @property
    def mode(self) -> Mode:
        """The mode this test actually runs in, once the tape's existence is taken into account."""
        return self.recorder.mode

    @property
    def stats(self) -> Any:
        """What this test has replayed and recorded so far."""
        return self.recorder.stats

    def patch(
        self,
        target: type,
        method: str = "invoke",
        *,
        build_request: RequestBuilder = default_request,
        codec: Codec = AUTO,
    ) -> AbstractContextManager[Recorder]:
        """Intercept one method for the duration of a `with` block."""
        return patched(target, method, self.recorder, build_request=build_request, codec=codec)

    def patch_all(
        self,
        targets: list[tuple[type, str]],
        *,
        build_request: RequestBuilder = default_request,
        codec: Codec = AUTO,
    ) -> AbstractContextManager[Recorder]:
        """Intercept several methods onto ONE tape, preserving the real call order."""
        return patched_all(targets, self.recorder, build_request=build_request, codec=codec)

    def langchain(
        self, *, local_tools: Iterable[str] = (), local_retrievers: Iterable[type | str] = ()
    ) -> AbstractContextManager[Recorder]:
        """Intercept every LangChain, LangGraph and DeepAgents call."""
        from llmtivo.langchain import patched_langchain

        return patched_langchain(
            self.recorder, local_tools=local_tools, local_retrievers=local_retrievers
        )

    def litellm(self) -> AbstractContextManager[Recorder]:
        """Intercept every LiteLLM call."""
        from llmtivo.litellm import patched_litellm

        return patched_litellm(self.recorder)

    def http(self, *, hosts: Iterable[str] = ()) -> AbstractContextManager[Recorder]:
        """Intercept provider SDKs used directly: OpenAI, Anthropic, Gemini, Mistral, Ollama, …"""
        from llmtivo.http import patched_http

        return patched_http(self.recorder, hosts=hosts)

    def bedrock(self) -> AbstractContextManager[Recorder]:
        """Intercept AWS Bedrock calls made with boto3."""
        from llmtivo.bedrock import patched_bedrock

        return patched_bedrock(self.recorder)

    def call(self, request: dict[str, Any], perform: Any, *, codec: Codec = AUTO) -> Any:
        """Route one call by hand, when patching is not the right tool."""
        return self.recorder.call(request, perform, codec=codec)


#: Services that libraries report to or fetch data from in the background. Blocked like any other
#: host, but a test does not FAIL for it: nothing here answers a model call.
_BACKGROUND = (
    "smith.langchain.com",
    "posthog.com",
    "sentry.io",
    "githubusercontent.com",
    "openaipublic.blob.core.windows.net",
)


def _allowed_hosts(config: pytest.Config) -> list[str]:
    raw = str(config.getoption("--llmtivo-allowed-hosts") or "")
    return [h.strip() for h in raw.split(",") if h.strip()]


@pytest.fixture(scope="session")
def llmtivo_store(pytestconfig: pytest.Config) -> CassetteStore:
    """The cassette store for the session. Override to plug in a database backend."""
    return FileStore(Path(str(pytestconfig.getoption("--llmtivo-dir"))))


@pytest.fixture(scope="session")
def llmtivo_redact() -> Callable[[str], str] | None:
    """Override to rewrite every string before it is written — personal data, internal names.

    Requests are fingerprinted as rewritten, so it has to leave its own output alone."""
    return None


@pytest.fixture(scope="session")
def llmtivo_normalizers() -> Iterable[Normalizer]:
    """Override to name what differs on every run, such as today's date, so that it is not taken
    for a changed prompt. See [llmtivo.normalizers]."""
    return ()


@pytest.fixture
def llmtivo_model(request: pytest.FixtureRequest) -> str:
    """The model to test with: each of the `llmtivo_models` setting in turn. See
    [llmtivo.matrix]."""
    if not hasattr(request, "param"):
        pytest.fail(
            "the llmtivo_model fixture has no models to run for: list them in the llmtivo_models "
            "setting of your pytest configuration",
            pytrace=False,
        )
    return str(request.param)


def _succeeded(report: Any) -> bool:
    """Whether the test ended as it was meant to, an expected failure included."""
    return report is not None and (report.passed or hasattr(report, "wasxfail"))


def _mode_of(node: pytest.Item) -> Mode:
    """The run's mode, unless this test's marker names its own."""
    marker = node.get_closest_marker("llmtivo")
    if marker and marker.args:
        return Mode(str(marker.args[0]).replace("-", "_"))
    return node.config.stash[_MODE_KEY]


def _guarding(recorder: Recorder, config: pytest.Config) -> AbstractContextManager[None]:
    """The network guard, when this test is replaying.

    REPLAY promises the network is never touched. The recorder can only keep that promise for calls
    that reach it; anything going around the seam — an unpatched client, an HTTP call inside a tool
    — would be billed by a suite reporting itself as replaying. Derived from the mode rather than a
    flag, because an opt-in guard is one nobody sets. From the RECORDER's mode: `record-new` on a
    test that has a tape is a replay."""
    if not recorder.mode.strict:
        return contextlib.nullcontext()

    def on_block(host: str, error: NetworkBlocked) -> None:
        if not host.endswith(_BACKGROUND):
            recorder.violations.append(error)

    return blocked_network(_allowed_hosts(config), on_block=on_block)


def _allows(node: pytest.Item, what: str) -> bool:
    marker = node.get_closest_marker("llmtivo")
    return marker is not None and bool(marker.kwargs.get(what, False))


def _note_unplayed(node: pytest.Item, recorder: Recorder) -> None:
    """Say that the tape is longer than the code, or fail for it when asked to."""
    if not _succeeded(getattr(node, "rep_call", None)) or not recorder.unplayed:
        return
    said = (
        f"{recorder.unplayed} recorded interaction(s) were never reached — the tape is "
        f"longer than the code; re-record this test"
    )
    node.add_report_section("teardown", "llmtivo", said)
    strict = node.config.getoption("--llmtivo-strict") or node.config.getini("llmtivo_strict")
    if strict and not _allows(node, "allow_unplayed"):
        pytest.fail(said, pytrace=False)


def _fail_if_swallowed(node: pytest.Item, violations: list[Exception]) -> None:
    """Fail a test that passed although something in it was refused.

    An application's own `except Exception` (a retry, a fallback) swallows a miss as readily as a
    provider error, and the test then passes having been answered by nothing."""
    report = getattr(node, "rep_call", None)
    if (
        violations
        and not _allows(node, "allow_violations")
        and report is not None
        and report.passed
    ):
        pytest.fail(
            "the test passed, but these were raised during it and swallowed:\n"
            + "\n".join(f"  {type(v).__name__}: {v}" for v in violations),
            pytrace=False,
        )


@pytest.fixture
def llmtivo(
    request: pytest.FixtureRequest,
    llmtivo_store: CassetteStore,
    llmtivo_redact: Callable[[str], str] | None,
    llmtivo_normalizers: Iterable[Normalizer],
) -> Iterator[LLMTivo]:
    """A recorder scoped to THIS test, keyed by its nodeid."""
    node = request.node
    drifts: list[tuple[str, str, str]] = []
    recorder = Recorder(
        llmtivo_store,
        node.nodeid,
        mode=_mode_of(node),
        on_drift=lambda *a: drifts.append(a),
        redact=llmtivo_redact,
        normalizers=llmtivo_normalizers,
        staged=True,
    )
    node.stash[_RECORDER_KEY] = recorder
    with _guarding(recorder, request.config):
        yield LLMTivo(recorder)

    if drifts:
        # a re-recorded call is a real event: it cost money and the tape changed under you
        node.add_report_section(
            "teardown",
            "llmtivo",
            f"{len(drifts)} stale interaction(s) re-recorded — commit the cassette",
        )
    _fail_if_swallowed(node, recorder.violations)
    _note_unplayed(node, recorder)


def _put_away(item: pytest.Item, recorder: Recorder) -> None:
    """Commit or discard the recording of a test that was torn down cleanly."""
    report = getattr(item, "rep_call", None)
    keep = item.config.getoption("--llmtivo-keep-failed")
    if _succeeded(report):
        recorder.commit()
    elif keep and report is not None and report.failed:
        kept = item.config.stash[_REPORT_KEY].kept
        replacing = recorder.cassette.recorded_before
        if recorder.commit_failed(overwrite=keep == "overwrite"):
            kept[item.nodeid] = "kept, replacing its tape" if replacing else "kept"
        elif recorder.incomplete:
            kept[item.nodeid] = "NOT kept: a call in it was never finished"
    else:
        recorder.discard()


def _account(item: pytest.Item, recorder: Recorder | None) -> None:
    """Note what a test did, once its fixtures are done and before its recording is put away."""
    report = item.config.stash[_REPORT_KEY]
    if recorder is not None:
        recorder.settle()  # a stream left open is part of it
        report.add(item.nodeid, recorder, passed=_succeeded(getattr(item, "rep_call", None)))
        # also for a test that failed: another release may be the reason
        report.add_moved(item.nodeid, recorder.moved())
    if (model := model_of(item)) is not None and _ROW_KEY in item.stash:
        # with llmtivo off there may be an old tape, which this run has nothing to do with
        used = recorder.cassette.load() if recorder is not None and recorder.stats.total else []
        item.stash[_CELL_KEY] = measured(model, used)


def _compare(item: pytest.Item, recorder: Recorder | None) -> None:
    """Fill in a compared test's cell, once its teardown has been reported too."""
    if (cell := item.stash.get(_CELL_KEY, None)) is None:
        return
    reports = (getattr(item, f"rep_{when}", None) for when in ("setup", "call", "teardown"))
    # a test that means to provoke a miss does not fail because of it
    expected = recorder is None or _allows(item, "allow_violations")
    cell.outcome = outcome_of(
        [report for report in reports if report is not None],
        [] if recorder is None or expected else recorder.violations,
        on_tape=recorder is not None and recorder.cassette.exists(),
    )
    item.config.stash[_COMPARISON_KEY].add(item.stash[_ROW_KEY], str(model_of(item)), cell)
    del item.stash[_CELL_KEY]


@pytest.hookimpl(wrapper=True, tryfirst=True)
def pytest_runtest_teardown(item: pytest.Item) -> Generator[None, None, None]:
    """Put the recording in place, once EVERY fixture has been torn down.

    Until here nothing has touched the committed tape. A test that failed, was skipped, never
    reported at all (Ctrl-C), or could not clean up after itself leaves it exactly as it was. Only
    the first of those can be asked for, with `--llmtivo-keep-failed`."""
    recorder = item.stash.get(_RECORDER_KEY, None)
    try:
        yield
    except BaseException:
        try:
            _account(item, recorder)
        finally:
            if recorder is not None:
                recorder.discard()
        raise
    _account(item, recorder)
    if recorder is not None:
        _put_away(item, recorder)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: Any, call: Any) -> Generator[None, Any, None]:
    """Expose the call-phase result to the fixture, so a failed recording can be discarded."""
    outcome = yield
    setattr(item, f"rep_{call.when}", outcome.get_result())
    if call.when == "teardown":
        _compare(item, item.stash.get(_RECORDER_KEY, None))
        if _RECORDER_KEY in item.stash:
            del item.stash[_RECORDER_KEY]


def pytest_sessionfinish(session: pytest.Session) -> None:
    """Under `pytest-xdist`, send this process's totals to the one that prints them."""
    output = getattr(session.config, "workeroutput", None)
    if output is not None:
        output["llmtivo"] = session.config.stash[_REPORT_KEY].data()
        if (comparison := session.config.stash.get(_COMPARISON_KEY, None)) is not None:
            output["llmtivo_comparison"] = comparison.data()


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: Any, error: Any) -> None:
    """Add up the totals of a finished `pytest-xdist` worker."""
    if data := getattr(node, "workeroutput", {}).get("llmtivo"):
        node.config.stash[_REPORT_KEY].merge(data)
    if data := getattr(node, "workeroutput", {}).get("llmtivo_comparison"):
        node.config.stash[_COMPARISON_KEY].merge(data)


def _report_comparison(terminalreporter: Any, config: pytest.Config) -> None:
    """Print the comparison and write it, whichever was asked for."""
    if (comparison := config.stash.get(_COMPARISON_KEY, None)) is None:
        return
    if not comparison.rows:  # nothing ran, or was only collected: no reason to lose an old file
        terminalreporter.write_line("nothing to compare: no test that ran uses llmtivo_model")
        return
    listed, prices = config.stash[_MODELS_KEY], config.stash[_PRICES_KEY]
    if config.getoption("--llmtivo-compare"):
        terminalreporter.write_sep("-", "llmtivo: models compared")
        for line in comparison.table(listed, prices):
            terminalreporter.write_line(line)
    if file := config.getoption("--llmtivo-compare-json"):
        path = Path(str(file))
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(comparison.as_json(listed, prices), indent=2, ensure_ascii=False)
        path.write_text(text + "\n", encoding="utf-8")
        terminalreporter.write_line(f"comparison written to {path}")


def pytest_terminal_summary(terminalreporter: Any, exitstatus: int, config: pytest.Config) -> None:
    """What the run cost, and what is wrong with its tapes — silence here is how a billing suite
    hides."""
    mode = config.stash.get(_MODE_KEY, None)
    if mode is not None and mode is not Mode.OFF:
        _report_run(terminalreporter, config, mode)
    _report_comparison(terminalreporter, config)


def _report_run(terminalreporter: Any, config: pytest.Config, mode: Mode) -> None:
    report = config.stash[_REPORT_KEY]
    terminalreporter.write_sep(
        "-", f"llmtivo: mode={mode.value} dir={config.getoption('--llmtivo-dir')}"
    )
    terminalreporter.write_line(report.headline())
    for line in report.details(config.stash[_PRICES_KEY]):
        terminalreporter.write_line(line)
