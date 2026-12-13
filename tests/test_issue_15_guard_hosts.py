"""What the network guard lets through, and for how long it stands."""

from __future__ import annotations

import socket

import pytest

from llmtivo.guard import NetworkBlocked, blocked_network


def test_a_host_can_be_allowed_by_name():
    """Needs real DNS, since a name that resolves to somewhere else is the whole case."""
    try:
        socket.create_connection(("example.com", 80), timeout=5).close()
    except OSError:
        pytest.skip("this machine cannot reach example.com")
    with blocked_network(["example.com"]):
        socket.create_connection(("example.com", 80), timeout=5).close()


def test_a_host_that_is_not_allowed_is_named():
    with blocked_network(["example.com"]), pytest.raises(NetworkBlocked, match=r"api\.openai\.com"):
        socket.create_connection(("api.openai.com", 443), timeout=5)


@pytest.mark.skipif(not hasattr(socket, "AF_UNIX"), reason="no Unix sockets here")
def test_a_unix_socket_is_local(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # a relative path stays under the socket path length limit
    with socket.socket(socket.AF_UNIX) as server, socket.socket(socket.AF_UNIX) as client:
        server.bind("s")
        server.listen()
        with blocked_network():
            client.connect("s")


def test_leaving_an_inner_block_keeps_the_outer_one():
    with blocked_network():
        with blocked_network():
            pass
        with socket.socket() as client, pytest.raises(NetworkBlocked):
            client.settimeout(0.2)
            client.connect(("192.0.2.1", 80))
