"""Cassette storage — a pluggable backend, with the filesystem as the default.

THE DEFAULT IS THE FILESYSTEM. A cassette is an artifact of the repo: reviewable in a diff, carried
by the same git history as the test that produced it, and needing nothing booted. A database (or any
other service) is a legitimate BACKEND for teams that want one, but it is never a prerequisite for
running the tests.

## The wire format, and why

`<name>.jsonl.zst` — JSON Lines, one interaction per line, compressed with zstandard. Every recorded
byte is kept: the format is LOSSLESS, so a replayed response is exactly what the model returned.

Measured on a real corpus of model output (26 interactions, 65 KiB of generated Kotlin + prompts):

    codec              size      ratio   compress   decompress
    gzip -6           12.3 KiB    5.3x      1.6 ms      0.2 ms
    gzip -9           12.2 KiB    5.4x      2.6 ms      0.2 ms
    zstd -3           13.2 KiB    5.0x      0.1 ms     <0.1 ms
    zstd -9           11.9 KiB    5.5x      0.6 ms     <0.1 ms   <- chosen
    zstd -19          11.4 KiB    5.7x     15.5 ms     <0.1 ms
    msgpack + zstd-3  13.3 KiB    4.9x

zstd -9 beats gzip -9 on BOTH axes — smaller output, ~4x faster to write, ~5x faster to read — so
there is no compression/performance trade to make here. Level 19 buys 4% more for 25x the write
cost, which a test suite writing thousands of interactions would feel. msgpack was rejected: the
payload is text (prompts and generated source), so binary framing saves ~5% before compression and
the compressor erases even that, while costing the ability to read a cassette with `zstdcat`.

JSONL rather than one document because recording APPENDS: each interaction is its own zstd frame, so
a run that dies halfway leaves every earlier interaction intact and replayable. zstd decodes
concatenated frames as a single stream, so appending stays a plain `open(..., "ab")`.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Protocol, runtime_checkable

import zstandard as zstd

#: The compression level. See the table above — the knee of the curve for this workload.
LEVEL = 9

#: Ends the name of a recording in progress. `~` cannot occur in a cassette name, so this can never
#: be mistaken for a test's own tape.
PARTIAL = "~partial"


@runtime_checkable
class CassetteStore(Protocol):
    """Where cassettes live. Implement this to back cassettes with a database or object store.

    A store MAY also offer `replace(source, target)`, renaming one cassette over another in a single
    step. It is what makes finishing a recording atomic; without it the lines are copied."""

    def exists(self, name: str) -> bool:
        """Whether a cassette has been recorded under `name`."""
        ...

    def read_lines(self, name: str) -> list[str]:
        """Every recorded line, in recorded order. Empty when the cassette does not exist."""
        ...

    def append_line(self, name: str, line: str) -> None:
        """Append ONE line, durably — a crash must not lose the lines already written."""
        ...

    def delete(self, name: str) -> None:
        """Remove the cassette. Idempotent."""
        ...

    def names(self) -> list[str]:
        """Every cassette name in the store, sorted."""
        ...

    def size_bytes(self, name: str) -> int:
        """Stored size, for reporting. 0 when absent."""
        ...

    def compact(self, name: str) -> None:
        """Rewrite the cassette as compactly as the backend can, preserving every line.

        Called when a recording finishes CLEANLY. Appending gives crash-safety at a real cost:
        each interaction is its own zstd frame and compresses independently, so a tape of 26 real
        model responses stored 17.0 KiB per-frame against 11.3 KiB as one frame — 34% wasted. This
        buys that back without giving up the durable append, because it only runs once the tape is
        known complete. A no-op is a valid implementation.
        """
        ...


#: How much of a file to hand the decompressor at once.
_SLICE = 1 << 16


def _decompress(blob: bytes) -> tuple[bytes, bool]:
    """Every frame of `blob`, and whether the last one was cut short. Of that one, whole lines.

    An appended cassette has a frame per interaction. What follows a frame is handed back by the
    decompressor as a copy, so it is fed in slices rather than everything that is left."""
    done: list[bytes] = []
    at = 0
    while at < len(blob):
        frame = zstd.ZstdDecompressor().decompressobj()
        text: list[bytes] = []
        while not frame.eof and at < len(blob):
            piece = blob[at : at + _SLICE]
            text.append(frame.decompress(piece))
            at += len(piece) - len(frame.unused_data)
        if not frame.eof:
            cut = b"".join(text)
            return b"".join([*done, cut[: cut.rfind(b"\n") + 1]]), True
        done += text
    return b"".join(done), False


class FileStore:
    """The default store: one `<name>.jsonl.zst` per cassette under `root`."""

    SUFFIX = ".jsonl.zst"

    def __init__(self, root: Path | str, level: int = LEVEL) -> None:
        self.root = Path(root)
        self.level = level
        #: Cassettes whose last write was cut short, and the lines that survived it.
        self._torn: dict[str, list[str]] = {}

    def _path(self, name: str) -> Path:
        if name.endswith(PARTIAL):  # kept out of `*.jsonl.zst`, so it never looks like a tape
            return self.root / f"{name.removesuffix(PARTIAL)}{self.SUFFIX}.partial"
        return self.root / f"{name}{self.SUFFIX}"

    def exists(self, name: str) -> bool:
        """Whether there is a cassette called `name`."""
        return self._path(name).is_file()

    def read_lines(self, name: str) -> list[str]:
        """Every complete line. A final frame cut short by a crash is dropped, with a warning."""
        path = self._path(name)
        if not path.is_file():
            return []
        data, torn = _decompress(path.read_bytes())
        lines = [line for line in data.decode("utf-8").split("\n") if line.strip()]
        self._torn.pop(name, None)
        if torn:
            self._torn[name] = lines
            warnings.warn(
                f"{path} ends mid-write; kept the {len(lines)} complete interaction(s) before it",
                stacklevel=2,
            )
        return lines

    def append_line(self, name: str, line: str) -> None:
        """Add one line as a frame of its own, first repairing a tape that was cut short."""
        self.root.mkdir(parents=True, exist_ok=True)
        if (survivors := self._torn.pop(name, None)) is not None:
            # a frame written after a torn one makes the WHOLE file undecodable
            self.delete(name)
            for survivor in survivors:
                self.append_line(name, survivor)
        frame = zstd.ZstdCompressor(level=self.level).compress((line + "\n").encode("utf-8"))
        with self._path(name).open("ab") as fh:
            fh.write(frame)

    def delete(self, name: str) -> None:
        """Remove the cassette, if there is one."""
        self._torn.pop(name, None)
        self._path(name).unlink(missing_ok=True)

    def replace(self, source: str, target: str) -> None:
        """Rename one cassette over another, atomically."""
        self._torn.pop(target, None)
        self._path(source).replace(self._path(target))

    def names(self) -> list[str]:
        """Every finished cassette, sorted."""
        if not self.root.is_dir():
            return []
        return sorted(p.name[: -len(self.SUFFIX)] for p in self.root.glob(f"*{self.SUFFIX}"))

    def size_bytes(self, name: str) -> int:
        """Size on disk, or 0."""
        path = self._path(name)
        return path.stat().st_size if path.is_file() else 0

    def compact(self, name: str) -> None:
        """Rewrite N appended frames as ONE, recovering the ratio the append cost us."""
        lines = self.read_lines(name)
        if len(lines) < 2:
            return
        blob = ("\n".join(lines) + "\n").encode("utf-8")
        frame = zstd.ZstdCompressor(level=self.level).compress(blob)
        tmp = self._path(name).with_suffix(".tmp")
        tmp.write_bytes(frame)
        tmp.replace(self._path(name))  # atomic: a crash mid-compact leaves the appended tape intact


class MemoryStore:
    """An in-process store — for LLMTivo's own tests, and for a throwaway session."""

    def __init__(self) -> None:
        self._data: dict[str, list[str]] = {}

    def exists(self, name: str) -> bool:
        return name in self._data

    def read_lines(self, name: str) -> list[str]:
        return list(self._data.get(name, []))

    def append_line(self, name: str, line: str) -> None:
        self._data.setdefault(name, []).append(line)

    def delete(self, name: str) -> None:
        self._data.pop(name, None)

    def replace(self, source: str, target: str) -> None:
        self._data[target] = self._data.pop(source)

    def names(self) -> list[str]:
        return sorted(n for n in self._data if not n.endswith(PARTIAL))

    def size_bytes(self, name: str) -> int:
        return sum(len(line) + 1 for line in self._data.get(name, []))

    def compact(self, name: str) -> None:
        """Nothing to compact in memory — the protocol allows a no-op."""
