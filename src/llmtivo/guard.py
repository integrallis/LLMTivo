"""The network guard — making `REPLAY` mean replay for calls that never reach the seam.

[Recorder][llmtivo.recorder.Recorder] raises on a miss, which covers every client LLMTivo was
pointed at and nothing else. A model call that goes AROUND the seam — a provider SDK used directly,
an embedding client nobody patched, an HTTP call inside an agent's tool — reaches the real network
from a suite reporting itself as replaying. It is billed, it is non-deterministic, and it looks
exactly like a pass. That is the same silence this library exists to break, one level up.

    from llmtivo.guard import blocked_network

    with blocked_network():
        run_the_suite()

Borrowed from pytest-recording, including the shape of the fix: only `connect` and `connect_ex` are
patched, never `socket.socket` itself. A test suite legitimately talks to local services — a
database, a fixture server — and blocking those turns a guard against surprise SPENDING into a guard
against testing. Loopback and Unix sockets are allowed by default; anything else needs naming.

Clients resolve a name BEFORE they connect, so `connect` only ever sees an address. Resolution is
therefore watched too: it is where a host can be allowed by name, and where the error learns that
the address it stopped was `api.openai.com`.

**What this cannot see.** A connection opened BEFORE the block, such as one kept alive in a client's
pool, is already past it. A client with its own network stack (gRPC, anything in Rust or Go) and a
subprocess never touch Python's `socket`. uvloop does not either, so its loop is covered separately.
"""

from __future__ import annotations

import asyncio
import contextlib
import importlib
import importlib.util
import ipaddress
import socket
import sys
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from typing import Any


class NetworkBlocked(RuntimeError):
    """Raised when guarded code attempts an outbound connection."""


def _is_local(host: str) -> bool:
    """This machine. A test suite may always reach it; everything else has to be asked for."""
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        address: ipaddress.IPv4Address | ipaddress.IPv6Address = ipaddress.ip_address(
            host.partition("%")[0]
        )
    except ValueError:
        return False
    address = getattr(address, "ipv4_mapped", None) or address
    return address.is_loopback or address.is_unspecified


def _clean(host: Any) -> str:
    text = host.decode(errors="replace") if isinstance(host, (bytes, bytearray)) else str(host)
    return text.rstrip(".").lower()


def _is_address(host: str) -> bool:
    try:
        ipaddress.ip_address(host.partition("%")[0])
    except ValueError:
        return False
    return True


class _Guard:
    """One `blocked_network()` block: what it allows, and what it has seen resolved."""

    def __init__(
        self, allowed: Sequence[str], on_block: Callable[[str, NetworkBlocked], None] | None
    ) -> None:
        self.allowed = {_clean(h) for h in allowed}
        self.on_block = on_block
        #: The guard this one is nested in. Its rules are replaced, but it still hears of refusals.
        self.outer: _Guard | None = getattr(socket.socket.connect, "__guard__", None)
        #: Addresses that an allowed name resolved to.
        self.resolved: set[str] = set()

    def permits(self, host: str) -> bool:
        """Whether this guard lets a connection to `host` through."""
        return host in self.allowed or host in self.resolved or _is_local(host)

    def refuse(self, host: str) -> NetworkBlocked:
        # naming the host IS the diagnosis: it says which un-recorded client tried to call out
        """The error to raise for `host`, having told every guard this one is nested in."""
        error = NetworkBlocked(
            f"network is blocked — {host} was contacted while replaying. Some call is not going "
            f"through LLMTivo, so it would hit the real API and be billed. Record it, patch its "
            f"client, or pass allowed_hosts=['{host}'] if it is a local service."
        )
        guard: _Guard | None = self
        while guard is not None:
            if guard.on_block:
                guard.on_block(host, error)
            guard = guard.outer
        return error

    def connect(self, original: Any) -> Any:
        """`socket.connect`, for permitted hosts only."""

        def network_guard(sock: Any, address: Any, *args: Any, **kwargs: Any) -> Any:
            if sock.family != getattr(socket, "AF_UNIX", None):  # a Unix socket is always local
                inet = sock.family in (socket.AF_INET, socket.AF_INET6)
                host = _clean(address[0] if inet and isinstance(address, tuple) else address)
                if not self.permits(host):
                    raise self.refuse(host)
            return original(sock, address, *args, **kwargs)

        network_guard.__guard__ = self  # type: ignore[attr-defined]
        return network_guard

    def getaddrinfo(self, original: Any) -> Any:
        """Name resolution, for permitted hosts only, remembering where each one resolved to."""

        def guarded_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
            name = "" if host is None else _clean(host)
            # an address is judged when it is connected to; a server resolves its own name to bind
            if not name or _is_address(name) or name == _clean(socket.gethostname()):
                return original(host, *args, **kwargs)
            if not self.permits(name):
                raise self.refuse(name)
            found = original(host, *args, **kwargs)
            self.resolved.update(_clean(entry[4][0]) for entry in found)
            return found

        return guarded_getaddrinfo

    def create_connection(self, original: Any) -> Any:
        """The same check for an event loop that never calls `socket.connect`."""

        async def guarded_create_connection(
            loop: Any, factory: Any, host: Any = None, *args: Any, **kwargs: Any
        ) -> Any:
            if host is not None and not self.permits(name := _clean(host)):
                raise self.refuse(name)
            return await original(loop, factory, host, *args, **kwargs)

        return guarded_create_connection


def _native_loops() -> Iterator[type]:
    """Event loops that connect without going through `socket.socket.connect`."""
    if importlib.util.find_spec("uvloop") is not None:
        with contextlib.suppress(ImportError):
            yield importlib.import_module("uvloop").Loop
    if sys.platform == "win32":
        yield asyncio.ProactorEventLoop


@contextmanager
def _replaced(owner: Any, name: str, wrap: Callable[[Any], Any]) -> Iterator[None]:
    """Swap one attribute, and put back exactly what was there: possibly an OUTER guard."""
    declared = vars(owner).get(name)
    current = getattr(owner, name)
    # an inner block sets its own rules rather than adding to the outer one's
    replacement = wrap(getattr(current, "__guarded__", current))
    replacement.__guarded__ = getattr(current, "__guarded__", current)
    setattr(owner, name, replacement)
    try:
        yield
    finally:
        if declared is None:
            delattr(owner, name)
        else:
            setattr(owner, name, declared)


@contextmanager
def blocked_network(
    allowed_hosts: Sequence[str] | None = None,
    *,
    on_block: Callable[[str, NetworkBlocked], None] | None = None,
) -> Iterator[None]:
    """Refuse outbound connections for the duration of the block.

    This machine is always permitted; `allowed_hosts` adds names or addresses to it. Restored
    unconditionally, so a failure inside the block never leaves the network disabled for the rest of
    the run. `on_block` hears about each refusal, which the code that caused it may well swallow.
    """
    guard = _Guard(allowed_hosts or (), on_block)
    with contextlib.ExitStack() as stack:
        stack.enter_context(_replaced(socket.socket, "connect", guard.connect))
        stack.enter_context(_replaced(socket.socket, "connect_ex", guard.connect))
        stack.enter_context(_replaced(socket, "getaddrinfo", guard.getaddrinfo))
        for loop in _native_loops():
            stack.enter_context(_replaced(loop, "create_connection", guard.create_connection))
        yield
