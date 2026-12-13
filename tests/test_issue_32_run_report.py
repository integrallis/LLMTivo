"""#32: the summary says what was replayed, recorded, left over and spent."""

from __future__ import annotations

import pytest

from llmtivo.reporting import Report, parse_prices
from llmtivo.usage import tokens

pytest_plugins = ["pytester"]

READS = """
    from pathlib import Path

    def read(llmtivo, tmp_path, *names):
        for name in names:
            (tmp_path / name).write_text(name)
            with llmtivo.patch(Path, "read_text", build_request=lambda p, a, k: {"q": p.name}):
                assert (tmp_path / name).read_text() == name
"""


@pytest.fixture
def shorter(pytester):
    """Two tests, one of which now makes fewer calls than its tape holds."""
    pytester.makepyfile(reads=READS)
    both = """
        from reads import read

        def test_one(llmtivo, tmp_path): read(llmtivo, tmp_path, "a")

        def test_two(llmtivo, tmp_path): read(llmtivo, tmp_path, "a", "b", "c")
    """
    path = pytester.makepyfile(test_it=both)
    recorded = pytester.runpytest("--llmtivo=record")
    recorded.stdout.fnmatch_lines(["0 replayed, 4 recorded"])
    path.write_text(path.read_text().replace(', "b", "c"', ""))
    return pytester


@pytest.mark.parametrize("workers", [[], ["-n", "2"]], ids=["alone", "xdist"])
def test_the_summary_counts_and_names_what_is_unplayed(shorter, workers):
    result = shorter.runpytest_subprocess(*workers)
    result.assert_outcomes(passed=2)
    result.stdout.fnmatch_lines(
        [
            "*llmtivo: mode=replay*",
            "2 replayed, 0 recorded, 1 test with unplayed recordings",
            "  test_it.py::test_two: 2 unplayed",
        ]
    )


@pytest.mark.parametrize("ini", [False, True])
def test_strict_fails_for_it(shorter, ini):
    if ini:
        shorter.makeini("[pytest]\nllmtivo_strict = true\n")
    result = shorter.runpytest(*([] if ini else ["--llmtivo-strict"]))
    result.assert_outcomes(passed=2, errors=1)
    result.stdout.fnmatch_lines(["*2 recorded interaction(s) were never reached*"])


def test_one_test_can_be_exempt(shorter):
    path = shorter.path / "test_it.py"
    mark = "import pytest\n\n@pytest.mark.llmtivo(allow_unplayed=True)\ndef test_two"
    path.write_text(path.read_text().replace("def test_two", mark))
    shorter.runpytest("--llmtivo-strict").assert_outcomes(passed=2)


def test_a_test_that_failed_is_not_also_blamed_for_stopping_early(shorter):
    path = shorter.path / "test_it.py"
    path.write_text(path.read_text() + "; assert False\n")
    result = shorter.runpytest("--llmtivo-strict")
    result.assert_outcomes(passed=1, failed=1)
    assert "unplayed" not in result.stdout.str()


@pytest.mark.parametrize(
    ("response", "used"),
    [
        ({"usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}}, (3, 2)),
        ({"usage": {"input_tokens": 3, "output_tokens": 2}}, (3, 2)),
        ({"usageMetadata": {"promptTokenCount": 3, "candidatesTokenCount": 2}}, (3, 2)),
        ({"usage": {"inputTokens": 3, "outputTokens": 2}}, (3, 2)),
        ({"done": True, "prompt_eval_count": 3, "eval_count": 2}, (3, 2)),
        # Anthropic's stream: what went in at the start, a running total of what came out
        (
            [
                {"message": {"usage": {"input_tokens": 3, "output_tokens": 1}}},
                {"usage": {"output_tokens": 2}},
            ],
            (3, 2),
        ),
        ({"usage": {"prompt_tokens": 3, "total_tokens": 3}}, (3, 0)),
        ("text", (0, 0)),
        (None, (0, 0)),
    ],
)
def test_usage_is_read_in_every_providers_words(response, used):
    assert tokens(response) == used


def test_cost_needs_prices_and_says_what_it_left_out():
    report = Report(tokens={"a": [1_000_000, 500_000], "b": [10, 10]})
    assert report.details({}) == ["tokens on tape: 1,000k in / 500k out (a, b)"]
    prices = parse_prices(["a = 0.15 / 0.60"])
    assert report.details(prices)[-1] == "worth $0.4500, without b"


def test_a_price_that_is_not_one_is_an_error(pytester):
    pytester.makeini("[pytest]\nllmtivo_prices =\n    gpt = cheap\n")
    result = pytester.runpytest()
    assert "gpt = cheap" in result.stderr.str()
    assert result.ret == pytest.ExitCode.USAGE_ERROR


def test_the_summary_is_plain_ascii():
    """Windows writes redirected output in its own code page, and CI logs are read as UTF-8."""
    report = Report(1, 2, 3, unplayed={"t": 4}, tokens={"a": [1, 2]})
    said = [report.headline(), *report.details({"a": (1, 1)})]
    assert report.headline() == "1 replayed, 2 recorded, 3 drifted, 1 test with unplayed recordings"
    assert all(line.isascii() for line in said)
