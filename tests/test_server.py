import asyncio
import json
import socket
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
from minillm.server.app import create_app
from minillm.server.async_engine import AsyncEngine

MODEL = "qwen2.5-0.5b-instruct"
QUESTION = "Explain in two sentences why the sky is blue."


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server(model, tok):
    engine = Engine(model, tok.eos_ids, max_batch=8, max_len=512, kv_cache_gb=0.25)
    async_engine = AsyncEngine(engine, max_waiting=64)
    app = create_app(async_engine, tok, MODEL)
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.time() + 60
    while not srv.started:
        assert time.time() < deadline and thread.is_alive(), "server did not start"
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", async_engine
    srv.should_exit = True
    thread.join(timeout=30)


@pytest.fixture
def client(server):
    return openai.OpenAI(base_url=server[0] + "/v1", api_key="unused", max_retries=0)


def reference_text(model, tok, question, max_tokens):
    ids = generate_cached(model, tok.encode_chat(question), SamplingParams(temperature=0.0, max_tokens=max_tokens),
                          tok.eos_ids)
    return tok.decode(ids), ids


def wait_idle(async_engine, timeout=10.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not async_engine.engine.has_work() and async_engine.engine.blocks.num_used == 0:
            return True
        time.sleep(0.05)
    return False


def test_models_and_health(server, client):
    assert [m.id for m in client.models.list().data] == [MODEL]
    with urllib.request.urlopen(server[0] + "/health") as r:
        assert json.load(r) == {"status": "ok"}


def test_chat_matches_engine_greedy(model, tok, client):
    text, ids = reference_text(model, tok, QUESTION, 32)
    r = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": QUESTION}],
                                       temperature=0, max_tokens=32)
    assert r.choices[0].message.content == text
    assert r.choices[0].message.role == "assistant"
    assert r.usage.completion_tokens == len(ids)
    assert r.usage.prompt_tokens == len(tok.encode_chat(QUESTION))
    assert r.choices[0].finish_reason in ("stop", "length")


def test_streaming_matches_non_streaming(client):
    kwargs = dict(model=MODEL, messages=[{"role": "user", "content": QUESTION}], temperature=0, max_tokens=40)
    full = client.chat.completions.create(**kwargs)
    chunks = list(client.chat.completions.create(stream=True, stream_options={"include_usage": True}, **kwargs))
    text = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
    assert text == full.choices[0].message.content
    assert chunks[0].choices[0].delta.role == "assistant"
    finals = [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason]
    assert finals == [full.choices[0].finish_reason]
    assert chunks[-1].usage.completion_tokens == full.usage.completion_tokens
    assert len([c for c in chunks if c.choices]) > 5


@pytest.mark.parametrize("stream", [False, True])
def test_stop_string_truncates_output(model, tok, client, stream):
    text, _ = reference_text(model, tok, QUESTION, 40)
    words = text.split()
    stop = " " + words[len(words) // 2]
    cut = text.index(stop)
    kwargs = dict(model=MODEL, messages=[{"role": "user", "content": QUESTION}], temperature=0, max_tokens=40,
                  stop=[stop, "@@never@@"])
    if stream:
        chunks = list(client.chat.completions.create(stream=True, **kwargs))
        out = "".join(c.choices[0].delta.content or "" for c in chunks if c.choices)
        reason = [c.choices[0].finish_reason for c in chunks if c.choices and c.choices[0].finish_reason][0]
    else:
        r = client.chat.completions.create(**kwargs)
        out, reason = r.choices[0].message.content, r.choices[0].finish_reason
    assert out == text[:cut]
    assert reason == "stop"


def test_concurrent_requests_are_batched_and_exact(model, tok, server):
    questions = [f"Give me one fact about the number {n}." for n in range(8)]
    refs = [reference_text(model, tok, q, 24)[0] for q in questions]
    aclient = openai.AsyncOpenAI(base_url=server[0] + "/v1", api_key="unused", max_retries=0)
    peak_before = server[1].engine.peak_running

    async def ask(q):
        r = await aclient.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": q}],
                                                  temperature=0, max_tokens=24)
        return r.choices[0].message.content

    async def run_all():
        try:
            return await asyncio.gather(*(ask(q) for q in questions))
        finally:
            await aclient.close()

    outs = asyncio.run(run_all())
    assert outs == refs
    assert server[1].engine.peak_running >= max(peak_before, 2)


def test_text_completions_endpoint(client):
    r = client.completions.create(model=MODEL, prompt="The capital of France is", max_tokens=8, temperature=0)
    assert r.object == "text_completion"
    assert "Paris" in r.choices[0].text
    assert r.usage.completion_tokens <= 8


def test_invalid_requests_return_400(client, tok):
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "hi"}], n=2)
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "hi"}], temperature=5)
    with pytest.raises(openai.BadRequestError) as exc:
        client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "word " * 600}])
    assert exc.value.code == "context_length_exceeded"


def test_client_disconnect_cancels_request(server, client):
    url, async_engine = server
    assert wait_idle(async_engine)
    stream = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "Count to one thousand."}],
                                            max_tokens=400, stream=True, extra_body={"ignore_eos": True})
    for i, _ in enumerate(stream):
        if i == 5:
            break
    stream.close()
    assert wait_idle(async_engine), "aborted request kept running"
    assert async_engine.metrics.finished.get("abort", 0) >= 1


def test_overload_returns_429(server, client):
    async_engine = server[1]
    old = async_engine.max_waiting
    async_engine.max_waiting = 0
    try:
        with pytest.raises(openai.RateLimitError):
            client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "hi"}], max_tokens=4)
    finally:
        async_engine.max_waiting = old


def test_metrics_exposes_prometheus_text(server, client):
    client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": "hi"}], max_tokens=4)
    with urllib.request.urlopen(server[0] + "/metrics") as r:
        body = r.read().decode()
    for name in ["minillm_requests_finished_total", "minillm_generation_tokens_total", "minillm_kv_blocks_used",
                 "minillm_time_to_first_token_seconds_bucket", "minillm_requests_rejected_total"]:
        assert name in body
