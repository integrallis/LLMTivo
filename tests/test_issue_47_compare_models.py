"""#47: how the models of a run compare."""

from __future__ import annotations

import json

import pytest

from llmtivo.cassette import Interaction
from llmtivo.comparison import Cell, Comparison, measured, table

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


M = "llmtivo_model"
OWN = f'("{M}", ["g", "g-mini"])'


@pytest.mark.parametrize(
    ("marks", "arguments", "rows"),
    [
        # another parameter with the same value as the model, or one that starts like it
        (['("n", ["g", "g-mini"])'], "n", ["[g]", "[g-mini]"]),
        ([OWN, '("n", ["g", "g-mini"])'], "n", ["[g]", "[g-mini]"]),
        (['("n", ["g", "g-mini"])', OWN], "n", ["[g]", "[g-mini]"]),
        ([f'("n, {M}", [("g", "g"), ("g", "g-mini")])'], "n", ["[g]"]),
        # ids that do not say which model it is
        ([f'("{M}", ["g", "g-mini"], ids=["big", "small"])'], "", [""]),
        ([f'("{M}", [pytest.param("g", id="big"), "g-mini"])'], "", [""]),
        # the test's own ids are kept, and other values told apart
        (['("n", [{}, []], ids=["one", "two"])'], "n", ["[one]", "[two]"]),
        ([OWN, '("n", [{}, []])'], "n", ["[n0]", "[n1]"]),
        ([OWN, '("n", ["x" * 99, "y" * 99])'], "n", ["[n0]", "[n1]"]),
        ([OWN, '("n", [1, 1])'], "n", ["[1]", "[1]#2"]),
    ],
)
@pytest.mark.parametrize("workers", [[], ["-n2", "--dist=loadgroup"]], ids=["alone", "xdist"])
def test_rows_are_the_test_without_its_model(pytester, marks, arguments, rows, workers):
    pytester.makeini("[pytest]\nllmtivo_models =\n    g\n    g-mini\n")
    lines = ["import pytest", '@pytest.mark.xdist_group("x")']
    lines += [f"@pytest.mark.parametrize{mark}" for mark in marks]
    lines += [f"def test_it({', '.join(filter(None, [M, arguments]))}): pass"]
    pytester.makepyfile("\n".join(lines))
    compared = _compare(pytester, *workers, run="runpytest_subprocess")
    assert _outcomes(compared) == {f"test_it{row}": ["pass", "pass"] for row in rows}
    assert compared["same_tests"] is True


def _item(model, response, **more):
    return Interaction(1, "f", more.pop("request", {"messages": "q"}), response, model, **more)


USED = {"usage": {"input_tokens": 1_000_000}}


@pytest.mark.parametrize(
    ("items", "cost"),
    [
        ([_item("a", USED)], 1.0),
        ([_item("a", USED), _item("", USED)], None),  # a client that does not say its model
        ([_item("a", USED), _item("a", "no usage")], None),
        ([_item("a", USED), _item("judge", "no usage")], None),
        ([_item("a", USED), _item("local", "no usage")], 1.0),  # priced at nothing
        ([_item("a", USED), _item("a", None, error={"type": "x"})], 1.0),
        ([_item("a", USED), _item("", "found", request={"tool": "search"})], 1.0),
        ([_item("", "found", request={"retriever": "R"})], None),
        ([], None),
    ],
)
def test_a_cost_is_given_only_when_it_is_whole(items, cost):
    assert measured("a", items).cost({"a": (1, 1), "local": (0, 0)}) == cost


def test_answers_without_tokens_are_pointed_out():
    compared = Comparison()
    for model, response in (("a", USED), ("b", "no usage")):
        cell = measured(model, [_item(model, response)])
        cell.outcome = "pass"
        compared.add("t", model, cell)
    assert table(compared, [], {})[-1] == "More tokens than shown, as some answers do not say: b."


@pytest.mark.parametrize(
    ("compared", "called"),
    [("openai/a", "a"), ("a", "openai/a"), ("openai:a", "a"), ("openai:a", "openai/a")],
)
def test_the_release_is_found_whatever_the_prefix(compared, called):
    said = {"model": "a-2025-01-01", "choices": []}
    assert measured(compared, [_item(called, said)]).releases == ["a-2025-01-01"]
    assert measured(compared, [_item("judge", said)]).releases == []


def test_recording_and_replaying_measure_the_same(pytester):
    """With a stream left open, and a call made while the fixtures are torn down."""
    pytester.makeini("[pytest]\nllmtivo_models = a\n")
    pytester.makepyfile(
        """
        import pytest

        held = []
        used = {"usage": {"input_tokens": 100}, "model": "a-001"}

        @pytest.fixture
        def late(llmtivo, llmtivo_model):
            yield
            llmtivo.call({"model": llmtivo_model, "messages": "late"}, lambda: used)

        def test_it(llmtivo, llmtivo_model, late):
            request = {"model": llmtivo_model, "messages": "q"}
            held.append(llmtivo.recorder.stream(request, lambda: iter([used, used])))
            next(held[-1])
        """
    )
    recorded = _compare(pytester, "--llmtivo=record")
    assert recorded == _compare(pytester)
    assert recorded["totals"]["a"]["tokens_in"] == 200
    assert recorded["totals"]["a"]["releases"] == ["a-001"]


def test_a_test_that_provokes_a_miss_can_still_fail_by_itself(pytester):
    pytester.makeini("[pytest]\nllmtivo_models = a\n")
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.llmtivo(allow_violations=True)
        def test_it(llmtivo, llmtivo_model):
            with pytest.raises(Exception): llmtivo.call({"model": llmtivo_model}, lambda: 1)
            assert False
        """
    )
    assert _outcomes(_compare(pytester)) == {"test_it": ["FAIL"]}


def test_a_file_that_cannot_be_written_is_a_usage_error(suite):
    result = suite.runpytest("--llmtivo-compare-json=.")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*is a directory*"])


def test_collecting_does_not_replace_an_old_file(suite):
    before = _compare(suite, *RECORD)
    assert _compare(suite, "--collect-only") == before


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
    lines = table(compared, ["b"], {})
    assert lines[0].split() == ["b", "a"]
    assert lines[1].split() == ["t", "-", "pass"]
    assert "not over the same tests" in lines[-1]
