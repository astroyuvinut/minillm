import asyncio
import json
import socket
import string
import threading
import time
import urllib.request

import pytest
import torch

openai = pytest.importorskip("openai")
uvicorn = pytest.importorskip("uvicorn")

from minillm.engine.engine import Engine
from minillm.engine.sampler import SamplingParams
from minillm.generate import generate_cached
from minillm.model.config import Qwen2Config
from minillm.model.qwen2 import Qwen2
from minillm.server.app import create_app
from minillm.server.async_engine import AsyncEngine

EOS = 3
ALPHABET = string.ascii_letters + string.digits + " .,;:!?-"


class CharTokenizer:
    eos_ids = {EOS}

    def encode(self, text):
        return [4 + ALPHABET.index(c) if c in ALPHABET else 4 for c in text]

    def encode_chat(self, messages):
        return self.encode(" | ".join(m["content"] for m in messages))

    def decode(self, ids):
        return "".join(ALPHABET[(i - 4) % len(ALPHABET)] for i in ids if i >= 4)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=4 + len(ALPHABET), hidden_size=64, intermediate_size=160, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2)
    model = Qwen2(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.fill_(1.0) if name.endswith("norm.weight") else p.normal_(0.0, 0.3)
    return model


@pytest.fixture(scope="module")
def server(tiny):
    tok = CharTokenizer()
    engine = Engine(tiny, tok.eos_ids, max_batch=4, max_len=128, cuda_graphs=False)
    async_engine = AsyncEngine(engine, max_waiting=16)
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(create_app(async_engine, tok, "tiny", {"device": "cpu"},
                                                   ["https://demo.example"]), host="127.0.0.1", port=port,
                                        log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.time() + 30
    while not srv.started:
        assert time.time() < deadline and thread.is_alive()
        time.sleep(0.02)
    yield f"http://127.0.0.1:{port}", async_engine, tok
    srv.should_exit = True
    thread.join(timeout=10)


@pytest.fixture
def client(server):
    return openai.OpenAI(base_url=server[0] + "/v1", api_key="unused", max_retries=0)


def expected(model, tok, text, max_tokens):
    ids = generate_cached(model, tok.encode_chat([{"role": "user", "content": text}]),
                          SamplingParams(temperature=0.0, max_tokens=max_tokens), tok.eos_ids)
    return tok.decode(ids), ids


def drained(async_engine, timeout=5.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not async_engine.engine.has_work() and async_engine.engine.blocks.num_used == 0:
            return True
        time.sleep(0.02)
    return False


def chat(client, text, **kw):
    return client.chat.completions.create(model="tiny", messages=[{"role": "user", "content": text}], **kw)


def test_non_streaming_matches_engine(tiny, server, client):
    text, ids = expected(tiny, server[2], "hello there", 30)
    r = chat(client, "hello there", temperature=0, max_tokens=30)
    assert r.choices[0].message.content == text
    assert r.usage.completion_tokens == len(ids)


def test_streaming_matches_non_streaming(client):
    full = chat(client, "stream me", temperature=0, max_tokens=25)
    chunks = list(chat(client, "stream me", temperature=0, max_tokens=25, stream=True,
                       stream_options={"include_usage": True}))
    assert "".join(c.choices[0].delta.content or "" for c in chunks if c.choices) == full.choices[0].message.content
    assert chunks[-1].usage.completion_tokens == full.usage.completion_tokens


def test_stop_string(tiny, server, client):
    text, _ = expected(tiny, server[2], "stop test", 40)
    stop = text[10:13]
    r = chat(client, "stop test", temperature=0, max_tokens=40, stop=stop)
    assert r.choices[0].message.content == text[:text.index(stop)]
    assert r.choices[0].finish_reason == "stop"


def test_concurrent_requests(tiny, server):
    texts = [f"question {i}" for i in range(6)]
    refs = [expected(tiny, server[2], t, 15)[0] for t in texts]
    aclient = openai.AsyncOpenAI(base_url=server[0] + "/v1", api_key="unused", max_retries=0)

    async def run():
        try:
            rs = await asyncio.gather(*(aclient.chat.completions.create(
                model="tiny", messages=[{"role": "user", "content": t}], temperature=0, max_tokens=15) for t in texts))
            return [r.choices[0].message.content for r in rs]
        finally:
            await aclient.close()

    assert asyncio.run(run()) == refs


def test_disconnect_frees_blocks(server, client):
    stream = chat(client, "long one", max_tokens=100, stream=True, extra_body={"ignore_eos": True})
    for i, _ in enumerate(stream):
        if i == 3:
            break
    stream.close()
    assert drained(server[1])


def test_errors(server, client):
    with pytest.raises(openai.BadRequestError):
        chat(client, "x", n=3)
    with pytest.raises(openai.BadRequestError):
        chat(client, "a" * 200)
    server[1].max_waiting, old = 0, server[1].max_waiting
    try:
        with pytest.raises(openai.RateLimitError):
            chat(client, "x", max_tokens=2)
    finally:
        server[1].max_waiting = old


def test_metrics(server, client):
    chat(client, "metrics", max_tokens=3)
    with urllib.request.urlopen(server[0] + "/metrics") as r:
        body = r.read().decode()
    assert "minillm_requests_finished_total" in body and "minillm_time_to_first_token_seconds_count" in body
    with urllib.request.urlopen(server[0] + "/health") as r:
        assert json.load(r)["status"] == "ok"


def test_stats(server, client):
    chat(client, "stats", max_tokens=3)
    with urllib.request.urlopen(server[0] + "/v1/stats") as r:
        stats = json.load(r)
    assert stats["model"] == "tiny" and stats["device"] == "cpu" and stats["max_len"] == 128
    assert stats["requests_finished"] >= 1 and stats["generation_tokens"] >= 1
    assert stats["kv_blocks"] > 0 and 0 <= stats["kv_blocks_used"] <= stats["kv_blocks"]


def test_root(server):
    with urllib.request.urlopen(server[0] + "/") as r:
        root = json.load(r)
    assert root["model"] == "tiny" and "/v1/chat/completions" in root["endpoints"]


def test_cors(server):
    req = urllib.request.Request(server[0] + "/v1/chat/completions", method="OPTIONS", headers={
        "Origin": "https://demo.example", "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type"})
    with urllib.request.urlopen(req) as r:
        assert r.headers["access-control-allow-origin"] == "https://demo.example"
    req = urllib.request.Request(server[0] + "/v1/stats", headers={"Origin": "https://evil.example"})
    with urllib.request.urlopen(req) as r:
        assert r.headers.get("access-control-allow-origin") is None
