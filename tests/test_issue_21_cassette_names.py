"""One test, one tape: different test IDs must never share a file."""

from __future__ import annotations

import pytest

from llmtivo import FileStore
from llmtivo.cassette import test_id_to_name as to_name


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
