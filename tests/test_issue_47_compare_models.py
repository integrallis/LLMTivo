"""#47: how the models of a run compare."""

from __future__ import annotations

import json

import pytest

from llmtivo.comparison import Cell, Comparison

pytest_plugins = ["pytester"]

INI = """
[pytest]
llmtivo_models =
    x/good
    x/bad
llmtivo_prices =
    x/good = 1 / 10
    x/bad = 2 / 20
    {judge}
"""

TEST = """
import pytest

def ask(llmtivo, model, asks="q"):
    said = {"text": model, "model": f"{model}-001", "usage": {"input_tokens": 100, "output_tokens": 10}}
    return llmtivo.call({"model": model, "messages": asks}, lambda: said)["text"]

def test_easy(llmtivo, llmtivo_model):
    ask(llmtivo, llmtivo_model)

@pytest.mark.parametrize("n", [1, 2])
def test_hard(llmtivo, llmtivo_model, n):
    answer = ask(llmtivo, llmtivo_model)
    llmtivo.call({"model": "judge", "messages": answer}, lambda: {"usage": {"input_tokens": 1000}})
    assert "good" in answer
"""


@pytest.fixture
def suite(pytester):
    pytester.makepyfile(test_m=TEST)
    pytester.makeini(INI.format(judge="judge = 1 / 1"))
    return pytester


def _compare(pytester, *options, run="runpytest"):
    getattr(pytester, run)("--llmtivo-compare-json=out/c.json", *options)
    return json.loads((pytester.path / "out/c.json").read_text(encoding="utf-8"))


def _outcomes(compared):
    return {
        test.partition("::")[2]: [cells[m]["outcome"] for m in compared["models"] if m in cells]
        for test, cells in compared["tests"].items()
    }


RECORD = ("--llmtivo=record", "--llmtivo-keep-failed=missing")


@pytest.mark.parametrize("workers", [[], ["-n", "2"]], ids=["alone", "xdist"])
def test_the_table_from_tapes_alone(suite, workers):
    suite.runpytest_subprocess(*RECORD, *workers)
    result = suite.runpytest_subprocess("--llmtivo-compare", *workers)
    result.assert_outcomes(passed=4, failed=2)
    result.stdout.fnmatch_lines(
        [
            "*llmtivo: models compared*",
            "  *x/good *x/bad",
            "test_m.py::test_easy *pass *pass",
            "test_m.py::test_hard?1? *pass *FAIL",
            "test_m.py::test_hard?2? *pass *FAIL",
            "passed *3/3 *1/3",
            "tokens in / out *2,300 / 30 *2,300 / 30",
            "cost *$0.0026 *$0.0032",
            "latency (as recorded) *0.0s *0.0s",
            "served by *x/good-001 *x/bad-001",
        ],
        consecutive=True,
    )
    result.stdout.no_fnmatch_line("*not over the same tests*")


def test_the_numbers_as_json(suite):
    recorded = _compare(suite, *RECORD)
    replayed = _compare(suite)
    assert recorded == replayed  # latency too: it is the recorded one
    assert replayed["models"] == ["x/good", "x/bad"]
    assert replayed["same_tests"] is True
    cell = replayed["tests"]["test_m.py::test_hard[1]"]["x/good"]
    assert cell["tokens"] == {"x/good": [100, 10], "judge": [1000, 0]}
    assert cell["cost"] == pytest.approx(0.0012)
    assert replayed["totals"]["x/bad"]["passed"] == 1


def test_a_failure_whose_recording_is_discarded_still_counts_in_that_run(suite):
    compared = _compare(suite, "--llmtivo=record")
    assert _outcomes(compared)["test_hard[1]"] == ["pass", "FAIL"]
    assert compared["totals"]["x/bad"]["tokens_in"] == 2300


def test_a_missing_tape_is_not_a_failure(suite):
    suite.runpytest("--llmtivo=record")  # the failures are not kept
    result = suite.runpytest("--llmtivo-compare")
    result.stdout.fnmatch_lines(
        [
            "test_m.py::test_hard?1? *pass *no tape",
            "passed *3/3 *1/1",
            "The totals are not over the same tests*",
        ]
    )
    assert _compare(suite)["same_tests"] is False


def test_a_stale_tape_is_not_a_failure_and_is_not_counted(suite):
    suite.runpytest(*RECORD)
    path = suite.path / "test_m.py"
    path.write_text(
        path.read_text().replace(
            "ask(llmtivo, llmtivo_model)\n\n", 'ask(llmtivo, llmtivo_model, "new")\n\n'
        )
    )
    compared = _compare(suite)
    assert _outcomes(compared)["test_easy"] == ["stale tape", "stale tape"]
    assert compared["totals"]["x/good"]["judged"] == 2
    assert compared["totals"]["x/good"]["tokens_in"] == 2200


def test_a_swallowed_miss_is_a_missing_tape(suite):
    path = suite.path / "test_m.py"
    path.write_text(
        path.read_text().split("def test_easy")[0] + "def test_easy(llmtivo, llmtivo_model):\n"
        "    try: ask(llmtivo, llmtivo_model)\n"
        "    except Exception: pass\n"
    )
    assert _outcomes(_compare(suite)) == {"test_easy": ["no tape", "no tape"]}


def test_a_cost_that_is_not_all_known_is_unknown(suite):
    suite.runpytest(*RECORD)
    suite.makeini(INI.format(judge=""))
    result = suite.runpytest("--llmtivo-compare")
    result.stdout.fnmatch_lines(["cost *unknown *unknown"])


def test_every_other_way_a_test_can_end(pytester):
    pytester.makeini("[pytest]\nllmtivo_models = m\n")
    pytester.makepyfile(
        """
        import pytest

        @pytest.fixture
        def broken(): raise RuntimeError
        @pytest.fixture
        def messy():
            yield
            raise RuntimeError

        def test_setup(llmtivo_model, broken): pass
        def test_teardown(llmtivo_model, messy): pass
        def test_skip(llmtivo_model): pytest.skip()
        @pytest.mark.xfail
        def test_xfail(llmtivo_model): assert False
        @pytest.mark.xfail
        def test_xpass(llmtivo_model): pass
        def test_other(): pass
        """
    )
    assert _outcomes(_compare(pytester)) == {
        "test_setup": ["error"],
        "test_teardown": ["error"],
        "test_skip": ["skipped"],
        "test_xfail": ["xfail"],
        "test_xpass": ["pass"],
    }


@pytest.mark.parametrize("mark", ['"n, llmtivo_model", [("a", "a"), ("a", "b")]', None])
def test_rows_are_the_test_without_its_model(pytester, mark):
    """Also when another parameter has the same value as the model."""
    marks = (
        [f"@pytest.mark.parametrize({mark})"]
        if mark
        else ['@pytest.mark.parametrize("n", ["a", "b"])']
    )
    pytester.makeini("[pytest]\nllmtivo_models =\n    a\n    b\n")
    pytester.makepyfile("import pytest\n" + marks[0] + "\ndef test_it(llmtivo_model, n): pass\n")
    expected = {"test_it[a]": ["pass", "pass"]}
    if mark is None:
        expected["test_it[b]"] = ["pass", "pass"]
    assert _outcomes(_compare(pytester)) == expected


def test_nothing_to_compare_says_so(pytester):
    pytester.makepyfile("def test_plain(): pass")
    result = pytester.runpytest("--llmtivo-compare")
    result.stdout.fnmatch_lines(["nothing to compare: no test that ran uses llmtivo_model"])


def test_it_is_only_there_when_asked_for(suite):
    suite.runpytest("--llmtivo=record").stdout.no_fnmatch_line("*models compared*")


def test_with_llmtivo_off_nothing_is_read_from_old_tapes(suite):
    suite.runpytest(*RECORD)
    compared = _compare(suite, "--llmtivo=off")
    assert _outcomes(compared)["test_easy"] == ["pass", "pass"]
    assert compared["totals"]["x/good"]["tokens_in"] == 0


def test_a_test_no_model_but_one_ran_is_a_gap():
    compared = Comparison()
    compared.add("t", "a", Cell("pass"))
    compared.add("u", "b", Cell("pass"))
    lines = compared.table(["b"], {})
    assert lines[0].split() == ["b", "a"]
    assert lines[1].split() == ["t", "-", "pass"]
    assert "not over the same tests" in lines[-1]
