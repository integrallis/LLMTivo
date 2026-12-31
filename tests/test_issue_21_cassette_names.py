"""One test, one tape: different test IDs must never share a file."""

from __future__ import annotations

import pytest

from llmtivo import FileStore
from llmtivo.cassette import test_id_to_name as to_name

pytest_plugins = ["pytester"]


@pytest.mark.parametrize(
    ("one", "other"), [("a/b", "a b"), ("é", "ü")], ids=["separators", "non-ascii"]
)
def test_different_ids_get_different_names(one, other):
    assert to_name(f"t.py::test_x[{one}]") != to_name(f"t.py::test_x[{other}]")


def test_a_long_parameter_still_gets_a_usable_file_name(tmp_path):
    name = to_name(f"t.py::test_x[{'a' * 300}]")
    store = FileStore(tmp_path)
    store.append_line(name, "{}")
    assert store.read_lines(name) == ["{}"]


@pytest.mark.parametrize("record_grouped", [True, False])
def test_a_tape_is_found_however_the_test_is_run(pytester, record_grouped):
    """`pytest-xdist` adds the group to a test's id, under `--dist=loadgroup` only."""
    pytester.makepyfile(
        """
        import pytest

        @pytest.mark.xdist_group("g")
        class TestIt:
            @pytest.mark.parametrize("n", ["a", "b@g"])
            def test_it(self, llmtivo, n):
                assert llmtivo.call({"model": "m", "messages": n}, lambda: n) == n
        """
    )
    grouped = ("-n2", "--dist=loadgroup")
    first, second = (grouped, ()) if record_grouped else ((), grouped)
    pytester.runpytest_subprocess("--llmtivo=record", *first).assert_outcomes(passed=2)
    pytester.runpytest_subprocess(*second).assert_outcomes(passed=2)
    pruned = pytester.runpytest_subprocess("--llmtivo-prune")
    pruned.stdout.fnmatch_lines(["Every tape belongs to a test."])
