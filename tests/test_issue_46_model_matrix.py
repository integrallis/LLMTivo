"""#46: one list of models, and a test that runs for each of them."""

from __future__ import annotations

import pytest

from llmtivo.matrix import chosen

pytest_plugins = ["pytester"]

TEST = """
def test_it(llmtivo, llmtivo_model):
    request = {"model": llmtivo_model, "messages": "hi"}
    assert llmtivo.call(request, lambda: llmtivo_model) == llmtivo_model
"""


@pytest.fixture
def suite(pytester):
    pytester.makepyfile(test_m=TEST)
    return pytester


def _list(pytester, *models):
    lines = "\n".join(f"    {model}" for model in models)
    pytester.makeini(f"[pytest]\nllmtivo_models =\n{lines}\n")


def _tapes(pytester):
    return {p.name: p.read_bytes() for p in pytester.path.glob("tests/cassettes/*")}


def test_only_a_new_model_is_recorded(suite):
    _list(suite, "x/a", "x/b")
    suite.runpytest("--llmtivo=record-new").stdout.fnmatch_lines(["0 replayed, 2 recorded"])
    before = _tapes(suite)
    assert len(before) == 2

    _list(suite, "y/c", "x/a", "x/b")  # wherever in the list it goes
    suite.runpytest("--llmtivo=record-new").stdout.fnmatch_lines(["2 replayed, 1 recorded"])
    after = _tapes(suite)
    assert len(after) == 3
    assert before.items() <= after.items()


def test_a_toml_list_works(suite):
    suite.makepyprojecttoml('[tool.pytest.ini_options]\nllmtivo_models = ["x/a", "x/b"]\n')
    suite.runpytest("--llmtivo=record").assert_outcomes(passed=2)


@pytest.mark.parametrize("workers", [[], ["-n", "2"]], ids=["alone", "xdist"])
def test_some_can_be_selected_and_find_the_same_tapes(suite, workers):
    _list(suite, "x/a", "x/b", "y/c")
    suite.runpytest_subprocess("--llmtivo=record").assert_outcomes(passed=3)
    result = suite.runpytest_subprocess("-v", "--llmtivo-models=y/c, x/a", *workers)
    result.assert_outcomes(passed=2)
    result.stdout.no_fnmatch_line("*x/b*")


@pytest.mark.parametrize(
    ("option", "said"),
    [("x/a,z", "*z not in llmtivo_models, which lists x/a*"), ("", "*names no model*")],
)
def test_a_wrong_selection_is_a_usage_error(suite, option, said):
    _list(suite, "x/a")
    result = suite.runpytest(f"--llmtivo-models={option}")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines([said])


def test_no_models_is_an_error_that_says_what_to_do(suite):
    result = suite.runpytest()
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*list them in the llmtivo_models setting*"])


def test_other_tests_are_left_alone(pytester):
    pytester.makepyfile("def test_plain(): pass")
    _list(pytester, "x/a", "x/b")
    pytester.runpytest().assert_outcomes(passed=1)


@pytest.mark.parametrize(
    "mark",
    [
        '"llmtivo_model", ["own"]',
        '"n, llmtivo_model", [(1, "own")]',
        '["n", "llmtivo_model"], [(1, "own")]',
        'argnames="llmtivo_model", argvalues=["own"]',
    ],
)
def test_a_test_can_name_its_own(pytester, mark):
    n = "n, " if '"n' in mark else ""
    pytester.makepyfile(
        f"""
        import pytest

        @pytest.mark.parametrize({mark})
        def test_own({n}llmtivo_model): assert llmtivo_model == "own"
        """
    )
    _list(pytester, "x/a", "x/b")
    pytester.runpytest().assert_outcomes(passed=1)


def test_it_combines_with_other_parameters_and_reaches_fixtures(pytester):
    pytester.makepyfile(
        """
        import pytest

        @pytest.fixture
        def client(llmtivo_model): return f"client of {llmtivo_model}"

        @pytest.mark.parametrize("n", [1, 2])
        def test_both(client, n): assert client in ("client of a", "client of b")
        """
    )
    _list(pytester, "a", "b")
    pytester.runpytest().assert_outcomes(passed=4)


def test_pruning_refuses_a_selection_and_deletes_nothing(suite):
    _list(suite, "x/a", "x/b")
    suite.runpytest("--llmtivo=record").assert_outcomes(passed=2)
    before = _tapes(suite)
    result = suite.runpytest("--llmtivo-prune=delete", "--llmtivo-models=x/a")
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*--llmtivo-models left some models out*"])
    assert _tapes(suite) == before

    _list(suite, "x/a")  # really gone
    suite.runpytest("--llmtivo-prune=delete").stdout.fnmatch_lines(["deleted: *x_b*"])
    assert len(_tapes(suite)) == 1


def test_a_model_listed_twice_runs_once():
    assert chosen(["a", "b", "a"], None) == ["a", "b"]


def test_a_selection_leaves_out_the_models_a_test_names_itself(pytester):
    """Running them would cost what was not asked for."""
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.parametrize("llmtivo_model", ["a", "own"])
        def test_own(llmtivo_model): pass
        def test_plain(): pass
        """
    )
    _list(pytester, "a", "b")
    pytester.runpytest("--llmtivo-models=a").assert_outcomes(passed=2, deselected=1)
    pytester.runpytest("--llmtivo-models=b").assert_outcomes(passed=1, deselected=2)
