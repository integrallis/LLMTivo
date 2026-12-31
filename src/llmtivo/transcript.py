"""A tape as something to read: who said what, and what came back.

Used by `llmtivo show`, and through it by `git diff`. So it leaves out what is different every time
a test is recorded (times, ids, token counts), and shows each message once, where it was first said.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from llmtivo.codec import FLOATS, TAG
from llmtivo.served import differs, served

if TYPE_CHECKING:
    from llmtivo.cassette import Interaction

#: Request fields that are shown as messages, or say nothing to a reader.
_NOT_OPTIONS = frozenset({"model", "messages", "input", "contents", "tools", "api_base"})

#: Where a call says what it is asking with.
_HISTORIES = ("messages", "input", "contents")

#: New every time, or ours.
_NOISE = frozenset({"id", "RequestId", "__lc_class__"})

#: A stream repeats itself when it ends: these events hold everything that was already streamed.
_REPEATS = ("completed", "done", "_stop", ".part.added")

#: Text, under the name each provider gives it.
_TEXT = ("content", "text", "delta", "thinking", "output_text")

#: A tool call's arguments, likewise.
_ARGUMENTS = ("arguments", "args", "input", "partial_json")


def plain(value: Any) -> Any:
    """A recorded value without what [llmtivo.codec] adds to rebuild it, or fields left empty."""
    if isinstance(value, list):
        return [plain(v) for v in value]
    if not isinstance(value, dict):
        return value
    if value.get(TAG) == FLOATS:
        return f"<{len(value['base64']) * 3 // 16} floats>"
    if "base64" in value and TAG in value:
        return f"<{len(value['base64']) * 3 // 4} bytes>"
    if TAG in value:
        inner = next((value[k] for k in ("fields", "items", "text", "data") if k in value), value)
        return plain(inner) if inner is not value else {k: v for k, v in value.items() if k != TAG}
    return {k: plain(v) for k, v in value.items() if k not in _NOISE and v not in (None, [], {})}


def _json(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _called(value: dict[str, Any]) -> str | None:
    """`name(arguments)` if this is a tool call, in any provider's spelling."""
    given = next((value[k] for k in _ARGUMENTS if k in value), None)
    if not isinstance(name := value.get("name"), str) or given is None:
        return None
    return f"calls {name}({_json(given)})"


def _said(value: Any) -> Iterator[str]:
    """Every piece of text and every tool call in a provider's answer, in order."""
    if isinstance(value, list):
        for item in value:
            yield from _said(item)
    elif isinstance(value, dict):
        if (call := _called(value)) is not None:
            yield call
            return
        for key, held in value.items():
            if isinstance(held, (dict, list)):
                yield from _said(held)
            elif isinstance(held, str) and key in _TEXT and held:
                yield held


def _streamed(chunks: list[Any]) -> str:
    """What a stream said, put back together."""
    pieces: list[str] = []
    for chunk in chunks:
        event = chunk.get("sse", chunk.get("line", chunk)) if isinstance(chunk, dict) else chunk
        event = event.get("data", event) if isinstance(event, dict) else event
        if isinstance(event, dict) and str(event.get("type", "")).endswith(_REPEATS):
            continue
        pieces += [event] if isinstance(event, str) and event != "[DONE]" else _fragments(event)
    return "".join(pieces)


def _fragments(value: Any) -> Iterator[str]:
    """Like `_said`, where a tool call's arguments arrive a few characters at a time."""
    if isinstance(value, list):
        for item in value:
            yield from _fragments(item)
    elif isinstance(value, dict):
        if isinstance(name := value.get("name"), str) and any(k in value for k in _ARGUMENTS):
            yield f"\ncalls {name} "
        for key, held in value.items():
            if isinstance(held, (dict, list)):
                yield from _fragments(held)
            elif isinstance(held, str) and key in (*_TEXT, *_ARGUMENTS):
                yield held


def _answer(item: Interaction) -> str:
    if item.error is not None:
        kind = str(item.error.get("type", "")).rpartition(":")[2]
        return f"raises {kind}: {item.error.get('message', '')}"
    response = plain(item.response)
    if isinstance(response, str):
        return response
    if item.meta.get("stream") and isinstance(response, list):
        return _streamed(response) or f"<{len(response)} chunks>"
    return "\n".join(_said(response)) or _json(response)


def _history(request: dict[str, Any]) -> list[tuple[str, str]]:
    """(who, what) for each message of a request."""
    raw: Any = next((request[k] for k in _HISTORIES if request.get(k)), [])
    said = []
    for message in raw if isinstance(raw, list) else [raw]:
        message = plain(message)
        if not isinstance(message, dict):
            said.append(("user", _json(message)))
            continue
        who = str(message.get("role") or message.get("type") or "user")
        rest = {k: v for k, v in message.items() if k not in ("role", "id")}
        said.append(
            (who, "\n".join(_said(rest)) or (_json(rest) if any(rest.values()) else "(nothing)"))
        )
    return said


def _by(item: Interaction) -> str:
    name = served(item.response) if item.model else ""
    return f" (served by {name})" if differs(item.model, name) else ""


def _block(mark: str, text: str) -> list[str]:
    first, *rest = text.strip("\n").split("\n")
    return [f"  {mark} {first}".rstrip(), *(f"    {line}".rstrip() for line in rest)]


def transcript(items: list[Interaction]) -> str:
    """Everything on a tape, as text."""
    lines = ["(failed when recorded)", ""] if any(i.outcome == "failed" for i in items) else []
    before: list[tuple[str, str]] = []
    for item in sorted(
        items, key=lambda i: i.ordinal
    ):  # concurrent calls are stored as they finish
        asked = plain(item.request)
        what = next(
            (f"{k} {asked[k]}" for k in ("tool", "retriever", "reranker") if k in asked), ""
        )
        lines.append(f"#{item.ordinal} {what or item.model or 'call'}{_by(item)}")
        history = _history(item.request)
        same = 0
        while same < min(len(before), len(history)) and before[same] == history[same]:
            same += 1
        if same:
            lines.append(f"  ... {same} earlier message(s)")
        for who, text in history[same:]:
            lines += _block(f"> {who}:", text)
        before = history or before  # a tool's call has none of its own
        for name, value in sorted(asked.items()):
            if name not in _NOT_OPTIONS and f"{name} {value}" != what:
                lines += _block(f"- {name}:", _json(value))
        lines += [*_block("<", _answer(item)), ""]
    return "\n".join(lines)
