"""Whether a call streams can depend on its ARGUMENTS, not on the function's type."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

from llmtivo import MemoryStore, Mode, Recorder, patched


class Table:
    def rows(self, path: str, *, stream: bool = False) -> Any:
        """All the rows, or a `csv.reader`: an iterator OBJECT, as SDKs return, not a generator."""
        lines = Path(path).read_text().splitlines()
        return csv.reader(lines) if stream else list(csv.reader(lines))


def test_a_function_that_streams_on_request_records_its_chunks(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text("a,b\n1,2\n")
    store, seen = MemoryStore(), []
    for mode in (Mode.RECORD, Mode.REPLAY):
        with patched(Table, "rows", Recorder(store, "t", mode=mode)):
            seen.append(list(Table().rows(str(path), stream=True)))
    assert seen == [[["a", "b"], ["1", "2"]]] * 2
