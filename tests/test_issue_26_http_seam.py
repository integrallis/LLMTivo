"""#26: provider SDKs used directly are recorded at the HTTP client they share."""

from __future__ import annotations

import asyncio
import json
import threading
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import httpx
import httpx2
import pytest

from llmtivo import CassetteMiss, MemoryStore, Mode, Recorder
from llmtivo.http import patched_http
from llmtivo.wire import Splitter, describe, read_body, write_body, write_piece

LIBRARIES = [pytest.param(httpx, id="httpx"), pytest.param(httpx2, id="httpx2")]
CHAT = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


class Files(SimpleHTTPRequestHandler):
    """Python's own file server, told about two more file types."""

    extensions_map = {  # noqa: RUF012 - overrides a class attribute of the standard library
        **SimpleHTTPRequestHandler.extensions_map,
        ".sse": "text/event-stream; charset=utf-8",
        ".ndjson": "application/x-ndjson",
    }

    def log_message(self, *_args: Any) -> None:
        pass


@pytest.fixture
def running(tmp_path):
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(Files, directory=tmp_path)) as serving:
        threading.Thread(target=serving.serve_forever, daemon=True).start()
        yield serving
        serving.shutdown()


@pytest.fixture
def server(running):
    return f"127.0.0.1:{running.server_port}"


def twice(app: Any, *hosts: str, between: Any = lambda: None) -> tuple[Any, Any, Recorder]:
    """What `app` returns live, then replayed."""
    store, results = MemoryStore(), []
    for mode in (Mode.RECORD, Mode.REPLAY):
        recorder = Recorder(store, "t", mode=mode)
        with patched_http(recorder, hosts=hosts):
            results.append(app())
        between()
    return results[0], results[1], recorder


# ---- which requests ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("url", "body", "model"),
    [
        ("https://api.openai.com/v1/chat/completions", CHAT, "m"),
        ("http://gpu-box:8000/v1/chat/completions", CHAT, "m"),
        ("https://proxy.corp/llm/openai/v1/responses", {"model": "m", "input": "hi"}, "m"),
        ("https://x.openai.azure.com/openai/deployments/d/chat/completions", CHAT, "m"),
        (
            "https://x.openai.azure.com/openai/deployments/d/embeddings?api-version=1",
            {"input": "hi"},
            "d",
        ),
        ("https://api.anthropic.com/v1/messages", CHAT, "m"),
        ("https://api.anthropic.com/v1/messages/count_tokens", CHAT, "m"),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/gemini:generateContent",
            {"contents": []},
            "gemini",
        ),
        (
            "https://generativelanguage.googleapis.com/v1beta/models/g:streamGenerateContent?alt=sse",
            {"contents": []},
            "g",
        ),
        ("http://localhost:11434/api/chat", CHAT, "m"),
        ("https://api.cohere.com/v2/chat", CHAT, "m"),
        ("https://api.cohere.com/v2/rerank", {"model": "m", "query": "q", "documents": []}, "m"),
        (
            "https://bedrock-runtime.us-east-1.amazonaws.com/model/claude/invoke",
            {"messages": []},
            "claude",
        ),
    ],
)
def test_a_model_call_is_recognised_wherever_it_goes(url, body, model):
    asked = describe(httpx.Request("POST", url, json=body))
    assert asked is not None
    assert asked["model"] == model


@pytest.mark.parametrize(
    ("method", "url", "body"),
    [
        ("POST", "https://chat.corp/v1/messages", {"to": "bob", "text": "hi"}),
        ("POST", "https://api.corp/surveys/1/responses", {"answers": [1]}),
        ("POST", "https://api.corp/users", CHAT),
        ("GET", "https://api.openai.com/v1/models", None),
        ("POST", "https://api.corp/v1/messages", None),
    ],
)
def test_anything_else_is_left_alone(method, url, body):
    assert describe(httpx.Request(method, url, json=body)) is None


def test_a_named_host_is_recorded_whatever_it_is_asked():
    request = httpx.Request("GET", "http://gpu-box:8000/v1/models?page=2&key=SECRET&token=SECRET")
    for hosts in (["gpu-box:8000"], ["gpu-box"]):
        asked = describe(request, hosts)
        assert asked["endpoint"] == "GET /v1/models"
        assert asked["url_query"] == {"page": "2"}
    assert describe(request, ["gpu-box:9000"]) is None


def test_an_upload_is_the_same_question_twice():
    def ask(data: bytes) -> Any:
        request = httpx.Request("POST", "http://gpu-box/files", files={"file": data})
        request.read()
        return describe(request, ["gpu-box"])

    assert ask(b"one") == ask(b"one") != ask(b"two")


# ---- replies -----------------------------------------------------------------------------

EVENTS = (
    b'event: start\ndata: {"a":1}\n\n: ping\n\n'
    b'data: {"text":"caf\xc3\xa9"}\r\n\r\nid: 3\ndata: one\ndata: two\n\ndata: [DONE]\n\n'
)


def pieces(kind: str, data: bytes, size: int) -> list[Any]:
    splitter = Splitter(httpx.Response(200, headers={"content-type": kind}))
    parts = [splitter.feed(data[i : i + size]) for i in range(0, len(data), size)]
    return [piece for part in [*parts, splitter.finish()] for piece in part]


@pytest.mark.parametrize("size", [1, 2, 7, 1000])
def test_events_are_whole_wherever_the_network_cut_them(size):
    found = pieces("text/event-stream", EVENTS, size)
    assert [p["sse"] for p in found] == [
        {"event": "start", "data": {"a": 1}},
        {"": "ping"},
        {"data": {"text": "café"}},
        {"id": "3", "data": "one\ntwo"},
        {"data": "[DONE]"},
    ]
    again = b"".join(write_piece(p) for p in found)
    assert pieces("text/event-stream", again, size) == found


def test_an_unfinished_event_is_not_lost():
    assert pieces("text/event-stream", b"data: one\n\ndata: tw", 4)[-1] == {"sse": {"data": "tw"}}


def test_lines_and_binary_frames():
    assert pieces("application/x-ndjson", b'{"a":1}\n{"a":2}\n', 3) == [
        {"line": {"a": 1}},
        {"line": {"a": 2}},
    ]
    frames = b"\x00\x01\xff\n\n\x02"
    assert b"".join(pieces("application/vnd.amazon.eventstream", frames, 2)) == frames


@pytest.mark.parametrize("body", [b'{"a":[1,null]}', b"plain", b"", b"\xff\x00", b"12"])
def test_a_body_comes_back(body):
    assert write_body(read_body(body)["body"]) == body


# ---- through a real server ---------------------------------------------------------------


@pytest.mark.parametrize("library", LIBRARIES)
def test_a_reply_replays_once_the_server_is_gone(tmp_path, running, server, library):
    (tmp_path / "models.json").write_text('{"data": ["a"], "b": 1, "a": 2}')

    def app() -> Any:
        with library.Client() as client:
            reply = client.get(f"http://{server}/models.json")
        assert isinstance(reply, library.Response)
        return reply.status_code, reply.headers["content-type"], reply.text, str(reply.url)

    def stop() -> None:
        running.shutdown()
        running.server_close()

    live, replayed, recorder = twice(app, server, between=stop)
    assert live[:3] == (200, "application/json", '{"data": ["a"], "b": 1, "a": 2}')
    assert json.loads(replayed[2]) == json.loads(live[2])
    assert list(json.loads(replayed[2])) == list(json.loads(live[2])), "in the same order"
    assert (*replayed[:2], replayed[3]) == (*live[:2], live[3])
    assert recorder.stats.replayed == 1


@pytest.mark.parametrize("library", LIBRARIES)
def test_an_async_reply_replays(tmp_path, server, library):
    (tmp_path / "models.json").write_text('{"data": ["a"]}')

    async def app() -> Any:
        async with library.AsyncClient() as client:
            return (await client.get(f"http://{server}/models.json")).json()

    live, replayed, _ = twice(lambda: asyncio.run(app()), server)
    assert replayed == live == {"data": ["a"]}


@pytest.mark.parametrize("library", LIBRARIES)
@pytest.mark.parametrize("name", ["a.sse", "a.ndjson"])
def test_a_stream_replays(tmp_path, server, library, name):
    (tmp_path / "a.sse").write_bytes(EVENTS)
    (tmp_path / "a.ndjson").write_text('{"a":1}\n{"a":2}\n')

    def app() -> list[str]:
        with library.stream("GET", f"http://{server}/{name}") as reply:
            return list(reply.iter_lines())

    async def aapp() -> list[str]:
        async with (
            library.AsyncClient() as client,
            client.stream("GET", f"http://{server}/{name}") as reply,
        ):
            return [line async for line in reply.aiter_lines()]

    for run in (app, lambda: asyncio.run(aapp())):
        live, replayed, recorder = twice(run, server)
        assert len(live) > 1
        assert replayed == live
        assert recorder.cassette.load()[0].meta["stream"]


def test_a_stream_left_early_is_recorded_as_far_as_it_got(tmp_path, server):
    (tmp_path / "a.ndjson").write_text("".join(f'{{"n":{n}}}\n' for n in range(5)))

    def app() -> str:
        with httpx.stream("GET", f"http://{server}/a.ndjson") as reply:
            return next(reply.iter_lines())

    live, replayed, recorder = twice(app, server)
    assert replayed == live == '{"n":0}'
    assert recorder.cassette.load()[0].meta["abandoned"]


def test_an_error_status_is_an_answer(server):
    live, replayed, _ = twice(lambda: httpx.get(f"http://{server}/nope").status_code, server)
    assert replayed == live == 404


@pytest.mark.parametrize("library", LIBRARIES)
def test_a_refused_connection_is_the_same_error_on_replay(library):
    def app() -> str:
        with pytest.raises(library.ConnectError) as refused:
            library.post("http://127.0.0.1:9/v1/chat/completions", json=CHAT)
        return str(refused.value)

    live, replayed, recorder = twice(app)
    assert replayed == live
    assert recorder.stats.replayed == 1


def test_other_traffic_is_neither_recorded_nor_served(tmp_path, server):
    (tmp_path / "a.txt").write_text("one")
    recorder = Recorder(MemoryStore(), "t", mode=Mode.REPLAY)
    with patched_http(recorder):
        assert httpx.get(f"http://{server}/a.txt").text == "one"
        with pytest.raises(CassetteMiss):
            httpx.post(f"http://{server}/v1/chat/completions", json=CHAT)
    assert recorder.stats.total == 0


def test_a_secret_split_across_events_is_not_on_the_tape(tmp_path, server):
    secret = "hunter2-hunter2"
    parts = [
        {"choices": [{"delta": {"content": part}}]} for part in ("my hunt", "er2-hun", "ter2!")
    ]
    (tmp_path / "a.sse").write_text("".join(f"data: {json.dumps(p)}\n\n" for p in parts))
    store = MemoryStore()
    recorder = Recorder(store, "t", mode=Mode.RECORD, secrets=[secret])
    with patched_http(recorder, hosts=[server]):
        assert "hunt" in httpx.get(f"http://{server}/a.sse").text
    tape = "\n".join(store.read_lines("t"))
    assert "my <REDACTED>" in tape
    assert "hunt" not in tape


@pytest.mark.parametrize("library", LIBRARIES)
def test_a_refusal_survives_the_client_that_wraps_and_retries_it(library):
    """As the OpenAI and Anthropic SDKs do, with anything their HTTP client raises."""
    recorder = Recorder(MemoryStore(), "t", mode=Mode.REPLAY)
    with pytest.raises(CassetteMiss), patched_http(recorder):
        for attempt in range(3):
            try:
                library.post("http://127.0.0.1:9/v1/chat/completions", json=CHAT)
            except Exception as exc:
                if attempt == 2:
                    raise ConnectionError("Connection error.") from exc
    assert len(recorder.violations) == 1


def test_an_applications_own_error_is_not_replaced():
    recorder = Recorder(MemoryStore(), "t", mode=Mode.REPLAY)
    with pytest.raises(KeyError), patched_http(recorder):
        raise KeyError from ValueError()


def test_everything_is_put_back():
    before = [c.send for lib in (httpx, httpx2) for c in (lib.Client, lib.AsyncClient)]
    recorder = Recorder(MemoryStore(), "t", mode=Mode.RECORD)
    with patched_http(recorder), pytest.raises(RuntimeError, match="already intercepted"):
        with patched_http(recorder):
            pass
    assert [c.send for lib in (httpx, httpx2) for c in (lib.Client, lib.AsyncClient)] == before


def test_off_records_nothing(tmp_path, server):
    (tmp_path / "a.txt").write_text("one")
    recorder = Recorder(MemoryStore(), "t", mode=Mode.OFF)
    with patched_http(recorder, hosts=[server]):
        assert httpx.get(f"http://{server}/a.txt").text == "one"
    assert recorder.stats.total == 0
