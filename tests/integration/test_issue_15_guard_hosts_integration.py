"""The guard as real clients meet it."""

from __future__ import annotations

import asyncio
import socket
import sys

import pytest
from openai import OpenAI

from llmtivo.guard import NetworkBlocked, blocked_network

pytestmark = pytest.mark.integration


def test_the_error_names_the_provider_host():
    with blocked_network(), pytest.raises(Exception) as caught:
        OpenAI(api_key="not-a-key", max_retries=0, timeout=5).models.list()
    error, chain = caught.value, []
    while error is not None:
        chain.append(error)
        error = error.__cause__ or error.__context__
    blocked = [str(e) for e in chain if isinstance(e, NetworkBlocked)]
    assert blocked, chain
    assert "api.openai.com" in blocked[0]


@pytest.mark.skipif(sys.platform == "win32", reason="uvloop does not support Windows")
def test_uvloop_does_not_bypass_the_guard():
    import uvloop

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 1))  # sends nothing; asks which address the OS would use
        except OSError:
            pytest.skip("this machine has no route off itself")
        address = probe.getsockname()[0]

    async def go() -> None:
        server = await asyncio.start_server(lambda _r, w: w.close(), address, 0)
        port = server.sockets[0].getsockname()[1]
        with blocked_network(), pytest.raises(NetworkBlocked):
            await asyncio.open_connection(address, port)
        server.close()

    uvloop.run(go())
