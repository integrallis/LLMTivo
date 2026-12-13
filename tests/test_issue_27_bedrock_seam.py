"""#27: Bedrock through boto3.

The client is boto3's own, and so is everything that writes requests and reads replies. What
answers it is a socket on this machine sending bytes in Bedrock's documented wire format, because
no AWS account is available to this suite. `tests/integration` has what Bedrock itself says to a
caller it does not know.
"""

from __future__ import annotations

import binascii
import json
import struct
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import boto3
import pytest
from botocore.config import Config
from botocore.eventstream import EventStream
from botocore.exceptions import ClientError, EventStreamError
from botocore.response import StreamingBody

from llmtivo import FingerprintDrift, MemoryStore, Mode, Recorder
from llmtivo.bedrock import bedrock_request, patched_bedrock

ASK: dict[str, Any] = {
    "modelId": "anthropic.claude",
    "system": [{"text": "Be brief."}],
    "messages": [{"role": "user", "content": [{"text": "hi"}]}],
    "inferenceConfig": {"maxTokens": 9},
    "toolConfig": {"tools": [{"toolSpec": {"name": "f", "inputSchema": {"json": {}}}}]},
}
NATIVE = {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 9}


def frame(kind: str, payload: dict[str, Any], message: str = "event") -> bytes:
    """One message of `application/vnd.amazon.eventstream`."""
    headers = b""
    for name, value in (
        (f":{message}-type", kind),
        (":content-type", "application/json"),
        (":message-type", message),
    ):
        headers += struct.pack("!B", len(name)) + name.encode()
        headers += struct.pack("!BH", 7, len(value)) + value.encode()
    body = json.dumps(payload).encode()
    prelude = struct.pack("!II", 16 + len(headers) + len(body), len(headers))
    prelude += struct.pack("!I", binascii.crc32(prelude))
    whole = prelude + headers + body
    return whole + struct.pack("!I", binascii.crc32(whole))


def chunk(text: str) -> dict[str, Any]:
    import base64

    said = json.dumps({"delta": {"text": text}}).encode()
    return {"bytes": base64.b64encode(said).decode()}


EVENTS = "application/vnd.amazon.eventstream"
REPLIES: dict[str, tuple[int, str, bytes]] = {
    "converse": (
        200,
        "application/json",
        json.dumps(
            {
                "output": {"message": {"role": "assistant", "content": [{"text": "PONG"}]}},
                "stopReason": "end_turn",
                "usage": {"inputTokens": 3, "outputTokens": 1, "totalTokens": 4},
                "metrics": {"latencyMs": 5},
            }
        ).encode(),
    ),
    "converse-stream": (
        200,
        EVENTS,
        frame("messageStart", {"role": "assistant"})
        + frame("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "PO"}})
        + frame("contentBlockDelta", {"contentBlockIndex": 0, "delta": {"text": "NG"}})
        + frame("messageStop", {"stopReason": "end_turn"}),
    ),
    "invoke": (200, "application/json", b'{"content":[{"text":"PONG"}]}'),
    "invoke-with-response-stream": (
        200,
        EVENTS,
        frame("chunk", chunk("hunter2-")) + frame("chunk", chunk("hunter2")),
    ),
}


class Wire(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["content-length"]))
        status, kind, body = self.server.replies[self.path.rpartition("/")[2]]  # type: ignore[attr-defined]
        self.send_response(status)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(body)))
        self.send_header("x-amzn-requestid", "r-1")
        if status >= 400:
            self.send_header("x-amzn-errortype", "ThrottlingException")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: Any) -> None:
        pass


@pytest.fixture
def server():
    with ThreadingHTTPServer(("127.0.0.1", 0), Wire) as serving:
        serving.replies = dict(REPLIES)  # type: ignore[attr-defined]
        threading.Thread(target=serving.serve_forever, daemon=True).start()
        yield serving
        serving.shutdown()


@pytest.fixture
def client(server):
    return boto3.client(
        "bedrock-runtime",
        region_name="us-east-1",
        endpoint_url=f"http://127.0.0.1:{server.server_port}",
        aws_access_key_id="unused",
        aws_secret_access_key="unused",
        config=Config(retries={"max_attempts": 1}),
    )


def twice(server: Any, app: Any, **options: Any) -> tuple[Any, Any, Recorder]:
    """What `app` gives live, then replayed with every reply of the server gone."""
    store, results = MemoryStore(), []
    for mode in (Mode.RECORD, Mode.REPLAY):
        recorder = Recorder(store, "t", mode=mode, **options)
        with patched_bedrock(recorder):
            results.append(app())
        server.replies.clear()
    assert recorder.stats.replayed == recorder.stats.total == 1
    return results[0], results[1], recorder


def test_converse(server, client):
    live, replayed, _ = twice(server, lambda: client.converse(**ASK))
    assert live["output"]["message"]["content"] == [{"text": "PONG"}]
    assert live["ResponseMetadata"]["HTTPStatusCode"] == 200
    assert replayed == live


def test_converse_stream(server, client):
    def app() -> Any:
        reply = client.converse_stream(**ASK)
        assert isinstance(reply["stream"], EventStream)
        return list(reply["stream"])

    live, replayed, _ = twice(server, app)
    said = [e["contentBlockDelta"]["delta"]["text"] for e in live if "contentBlockDelta" in e]
    assert said == ["PO", "NG"]
    assert replayed == live


def test_invoke_model_has_a_body_to_read(server, client):
    def app() -> Any:
        reply = client.invoke_model(modelId="m", body=json.dumps(NATIVE))
        assert isinstance(reply["body"], StreamingBody)
        return reply["contentType"], reply["body"].read()

    live, replayed, recorder = twice(server, app)
    assert live == ("application/json", b'{"content":[{"text":"PONG"}]}')
    assert replayed == live
    assert recorder.cassette.load()[0].request["messages"] == NATIVE["messages"]


def test_invoke_model_streams_bytes_and_a_secret_split_across_them_is_redacted(server, client):
    def app() -> list[bytes]:
        reply = client.invoke_model_with_response_stream(modelId="m", body=json.dumps(NATIVE))
        return [event["chunk"]["bytes"] for event in reply["body"]]

    live, replayed, recorder = twice(server, app, secrets=["hunter2-hunter2"])
    assert [json.loads(b)["delta"]["text"] for b in live] == ["hunter2-", "hunter2"]
    assert [json.loads(b)["delta"]["text"] for b in replayed] == ["<REDACTED>", ""]
    assert "hunter2" not in "".join(recorder.cassette.store.read_lines("t"))


def test_an_error_is_the_class_the_client_names(server, client):
    server.replies["converse"] = (429, "application/json", b'{"message":"Too many requests"}')

    def app() -> str:
        with pytest.raises(client.exceptions.ThrottlingException) as error:
            client.converse(**ASK)
        assert isinstance(error.value, ClientError)
        assert error.value.response["ResponseMetadata"]["HTTPStatusCode"] == 429
        return str(error.value)

    live, replayed, _ = twice(server, app)
    assert "Too many requests" in live
    assert replayed == live


def test_an_error_in_the_middle_of_a_stream_replays_after_what_came_before_it(server, client):
    server.replies["converse-stream"] = (
        200,
        EVENTS,
        frame("messageStart", {"role": "assistant"})
        + frame("modelStreamErrorException", {"message": "gone"}, "exception"),
    )

    def app() -> list[Any]:
        seen: list[Any] = []
        with pytest.raises(EventStreamError) as error:
            seen.extend(event for event in client.converse_stream(**ASK)["stream"])
        return [seen, str(error.value)]

    live, replayed, _ = twice(server, app)
    assert "gone" in live[1]
    assert replayed == live


def test_a_changed_system_prompt_drifts_and_a_changed_limit_does_not(server, client):
    store = MemoryStore()
    with patched_bedrock(Recorder(store, "t", mode=Mode.RECORD)):
        client.converse(**ASK)
    with patched_bedrock(Recorder(store, "t", mode=Mode.REPLAY)):
        client.converse(**{**ASK, "inferenceConfig": {"maxTokens": 500}})
    with (
        patched_bedrock(Recorder(store, "t", mode=Mode.REPLAY)),
        pytest.raises(FingerprintDrift, match="Be brief"),
    ):
        client.converse(**{**ASK, "system": [{"text": "Be long."}]})


def test_tools_are_described_as_everywhere_else():
    asked = bedrock_request("Converse", ASK)
    assert asked["tools"] == [{"name": "f", "inputSchema": {"json": {}}}]
    assert asked["model"] == "anthropic.claude"


def test_other_services_are_left_alone(server):
    """S3 answers this bucket listing; the recorder would have refused it."""
    s3 = boto3.client(
        "s3",
        region_name="us-east-1",
        endpoint_url=f"http://127.0.0.1:{server.server_port}",
        aws_access_key_id="unused",
        aws_secret_access_key="unused",
        config=Config(retries={"max_attempts": 1}),
    )
    recorder = Recorder(MemoryStore(), "t", mode=Mode.REPLAY)
    with patched_bedrock(recorder), pytest.raises(ClientError):  # the server only takes POST
        s3.list_buckets()
    assert recorder.violations == []


def test_the_method_is_put_back():
    from botocore.client import BaseClient

    original = BaseClient._make_api_call
    with patched_bedrock(Recorder(MemoryStore(), "t", mode=Mode.RECORD)):
        assert BaseClient._make_api_call is not original
    assert BaseClient._make_api_call is original
