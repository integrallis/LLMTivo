"""The fingerprint llmtivo used before 0.2, and the text handling both versions share.

FROZEN. Every tape recorded back then is recognised by these exact digests, so a change here, even
one that looks like a fix, tells people their prompts changed when they did not. Improvements belong
in [llmtivo.keys], under a new version.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

_WS = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Collapse whitespace — a reformatted template is not a different question.

    Prompts live in Jinja files that get re-wrapped and re-indented constantly. Without this, a
    cosmetic edit invalidates a cassette and bills a re-record for a prompt whose MEANING never
    changed. Semantic edits still change the digest, which is the whole point.
    """
    return _WS.sub(" ", text).strip()


#: Characters of the digest kept. 16 hex chars ≈ 64 bits: collision-free at any test-suite scale,
#: short enough to eyeball in a cassette.
WIDTH = 16


def content_of(value: Any) -> str:
    """Canonical text for a message's content, whatever shape it arrives in.

    Content is not always a string: Anthropic returns a LIST OF BLOCKS for tool use, and multimodal
    messages carry lists everywhere. `str()` on those digests the Python REPR, whose dict key order
    is insertion order — so the same content, having been through JSON on its way to a cassette,
    orders its keys differently and hashes differently. Every replayed multi-turn agent run then
    drifts at the turn that quotes a previous structured response: the model behaved identically and
    the tape gets thrown away regardless. Sorted-key JSON is stable across that round trip.
    """
    if isinstance(value, str):
        return normalize(value)
    if isinstance(value, (dict, list, tuple)):
        return normalize(json.dumps(stable(value), separators=(",", ":"), sort_keys=True))
    return normalize(str(value))


def stable(value: Any) -> Any:
    """A JSON-safe, order-stable view of tool arguments."""
    if isinstance(value, dict):
        return {str(k): stable(v) for k, v in sorted(value.items())}
    if isinstance(value, (list, tuple)):
        return [stable(v) for v in value]
    if isinstance(value, (str, int, float, bool, type(None))):
        return value
    return str(value)


def compact(value: Any) -> bytes:
    """`value` as JSON, spelled the one way that is digested."""
    return json.dumps(value, separators=(",", ":"), sort_keys=True).encode("utf-8")


def digest_of(blob: bytes) -> str:
    """The fingerprint of some rendered JSON."""
    return hashlib.sha256(blob).hexdigest()[:WIDTH]


def messages_v1(request: dict[str, Any]) -> list[dict[str, str]]:
    """The role/content pairs, however the caller spelled them."""
    raw = request.get("messages") or request.get("input") or []
    if isinstance(raw, str):
        return [{"role": "user", "content": normalize(raw)}]
    out: list[dict[str, str]] = []
    for m in raw:
        if isinstance(m, dict):
            out.append(
                {"role": str(m.get("role", "")), "content": content_of(m.get("content", ""))}
            )
        else:  # a LangChain message object, or anything else with .content
            role = getattr(m, "type", None) or getattr(m, "role", "") or m.__class__.__name__
            out.append({"role": str(role), "content": content_of(getattr(m, "content", m))})
    return out


def _tool_names_v1(request: dict[str, Any]) -> list[str]:
    names: list[str] = []
    for t in request.get("tools") or []:
        if isinstance(t, dict):
            fn = t.get("function") if isinstance(t.get("function"), dict) else t
            name = fn.get("name") if isinstance(fn, dict) else None
            if name:
                names.append(str(name))
        elif (name := getattr(t, "name", None)) is not None:
            names.append(str(name))
    return sorted(names)


def fingerprint_v1(request: dict[str, Any]) -> str:
    """The digest used before versions were recorded. FROZEN: it is how old tapes are recognised."""
    material: dict[str, Any] = {
        "model": str(request.get("model", "")),
        "messages": messages_v1(request),
        "tools": _tool_names_v1(request),
    }
    # added only when present, so a chat call's digest is unchanged by tools existing as a concept
    # — a gratuitous change here would invalidate every cassette already committed
    if "texts" in request:  # an embedding: the texts ARE the question
        material["texts"] = stable(request.get("texts"))
    if "tool" in request:
        material["tool"] = str(request.get("tool", ""))
        material["args"] = stable(request.get("args"))
        material["kwargs"] = stable(request.get("kwargs"))
    return digest_of(compact(material))
