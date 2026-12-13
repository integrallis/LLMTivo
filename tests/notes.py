"""Text files, read for real: calls worth recording that need no network and cost nothing."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Iterator
from pathlib import Path


class Notes:
    """A folder of notes. Sync, async, whole and line by line, like any client worth recording."""

    def __init__(self, folder: Path, **notes: str | bytes) -> None:
        self.folder = folder
        for name, text in notes.items():
            (folder / name).write_bytes(text if isinstance(text, bytes) else text.encode())

    def read(self, name: str) -> str:
        return (self.folder / name).read_bytes().decode()

    def lines(self, name: str) -> Iterator[str]:
        with (self.folder / name).open("rb") as file:
            for line in file:
                yield line.decode().rstrip()

    async def aread(self, name: str) -> str:
        return await asyncio.to_thread((self.folder / name).read_text)

    async def alines(self, name: str) -> AsyncIterator[str]:
        for line in (await asyncio.to_thread((self.folder / name).read_text)).splitlines():
            yield line
