"""`llmtivo` — looking at tapes and looking after them.

llmtivo ls [DIR]             what there is
llmtivo show TAPE            one tape, readable
llmtivo diff A B             what changed between two recordings
llmtivo scan [DIR]           look for secrets; exits 1 if there are any
llmtivo migrate [DIR]        rewrite old tapes in the current, smaller format
llmtivo prune [DIR] [--yes]  tapes whose test no longer exists
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import io
import subprocess  # nosec B404
import sys
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llmtivo.cassette import FAILED, SCHEMA, Cassette, Interaction
from llmtivo.differences import places
from llmtivo.keys import VERSION
from llmtivo.redact import Redactor, env_secrets
from llmtivo.store import FileStore
from llmtivo.transcript import transcript

#: Where tapes are when nothing else is said, like the plugin's `--llmtivo-dir`.
_DEFAULT = "tests/cassettes"


def _tape(path: Path) -> Cassette:
    """The cassette in one file, whatever the file is called: git hands over a temporary copy."""
    if not path.is_file():
        raise FileNotFoundError(f"there is no tape at {path}")
    name = path.name.removesuffix(FileStore.SUFFIX)
    if path.name == name:
        raise ValueError(f"{path} is not a tape: the name does not end in {FileStore.SUFFIX}")
    return _named(FileStore(path.parent), name)


def _named(store: FileStore, name: str) -> Cassette:
    cassette = Cassette(store, name)
    # as it is stored: the name is already made, and must not be made into another
    cassette.name = cassette._active = cassette._source = name
    return cassette


def _tapes(folder: Path) -> Iterator[Cassette]:
    if not folder.is_dir():
        raise FileNotFoundError(f"there is no directory {folder}")
    store = FileStore(folder)
    for name in store.names():
        yield _named(store, name)


def _age(items: list[Interaction]) -> str:
    recorded = max((item.recorded_at for item in items), default="")
    if not recorded:
        return "?"
    days = (datetime.now(UTC) - datetime.fromisoformat(recorded)).days
    return "today" if days < 1 else f"{days}d"


def _ls(args: argparse.Namespace) -> int:
    rows = [("CALLS", "SIZE", "AGE", "TAPE", "MODELS")]
    for tape in _tapes(args.folder):
        summary = tape.summary()
        size = f"{summary['bytes'] / 1024:.1f}K"
        models = ", ".join(
            f"{model} (served by {', '.join(names)})"
            if (names := summary["served"].get(model))
            else model
            for model in summary["models"]
        )
        if summary["outcome"] == FAILED:
            models = f"{models} (failed when recorded)".lstrip()
        rows.append((str(summary["interactions"]), size, _age(tape.load()), tape.name, models))
    widths = [max(len(row[n]) for row in rows) for n in range(4)]
    for calls, size, age, name, models in rows:
        left = f"{calls:>{widths[0]}}  {size:>{widths[1]}}  {age:>{widths[2]}}"
        print(f"{left}  {name:{widths[3]}}  {models}".rstrip())
    return 0


def _show(args: argparse.Namespace) -> int:
    print(transcript(_tape(args.tape).load()), end="")
    return 0


def _diff(args: argparse.Namespace) -> int:
    a, b = (transcript(_tape(path).load()).splitlines() for path in (args.a, args.b))
    changes = list(difflib.unified_diff(a, b, str(args.a), str(args.b), lineterm=""))
    print("\n".join(changes), end="\n" if changes else "")
    return 1 if changes else 0


def _secrets_in(item: Interaction, redactor: Redactor) -> list[str]:
    """Where a recording holds something that would be redacted if it were made now."""
    held = {k: v for k, v in asdict(item).items() if k in ("request", "response", "error", "meta")}
    clean = {name: redactor.nested(value) for name, value in held.items()}
    if item.meta.get("stream"):  # it may be split across chunks
        clean["response"] = redactor.chunks(item.response)
    return places(held, clean)


def _scan(args: argparse.Namespace) -> int:
    redactor = Redactor(env_secrets())
    found = 0
    for tape in _tapes(args.folder):
        for item in tape.load():
            for place in _secrets_in(item, redactor):
                found += 1
                print(f"{tape.name} #{item.ordinal}: {place}")  # never the secret itself
    print(f"{found} secret(s) found" if found else "No secrets found")
    return 1 if found else 0


def _migrate(args: argparse.Namespace) -> int:
    for tape in _tapes(args.folder):
        items = tape.load()
        if any(item.schema < SCHEMA for item in items):
            before = tape.store.size_bytes(tape.name)
            tape.staged = True  # the old tape stays until the new one is complete
            tape.rewrite(items)
            tape.commit()
            print(f"{tape.name}: {before} -> {tape.store.size_bytes(tape.name)} bytes")
        if old := sum(item.fp < VERSION for item in items):
            # what was not stored cannot be digested, so this much needs the model
            print(f"{tape.name}: {old} call(s) keep the fingerprint of 0.1; re-record to update")
    return 0


def _prune(args: argparse.Namespace) -> int:
    option = "--llmtivo-prune=delete" if args.yes else "--llmtivo-prune"
    command = [sys.executable, "-m", "pytest", "-q", option, f"--llmtivo-dir={args.folder}"]
    return subprocess.run(command, check=False).returncode  # nosec B603


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="llmtivo", description="Look at and look after tapes.")
    commands = parser.add_subparsers(required=True, metavar="COMMAND")

    def command(name: str, run: Callable[[Any], int], about: str) -> argparse.ArgumentParser:
        added = commands.add_parser(name, help=about, description=about)
        added.set_defaults(run=run)
        return added

    command("show", _show, "print one tape, readable").add_argument("tape", type=Path)
    diff = command("diff", _diff, "compare two recordings")
    diff.add_argument("a", type=Path)
    diff.add_argument("b", type=Path)
    in_folder = [
        command("ls", _ls, "list tapes: calls, size, age and models"),
        command("scan", _scan, "look for secrets, and exit 1 if there are any"),
        command("migrate", _migrate, "rewrite old tapes in the current format"),
        prune := command("prune", _prune, "list tapes whose test no longer exists"),
    ]
    for added in in_folder:
        added.add_argument("folder", type=Path, nargs="?", default=Path(_DEFAULT))
    prune.add_argument("--yes", action="store_true", help="delete them")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command and return its exit status."""
    args = _parser().parse_args(argv)
    if isinstance(sys.stdout, io.TextIOWrapper):  # a model's words, on a Windows console
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        with contextlib.suppress(BrokenPipeError):  # `| head`
            return int(args.run(args))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"llmtivo: {error}", file=sys.stderr)
        return 2
    return 0
