import argparse
import asyncio
import json
import logging
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, PlainTextResponse, Response, StreamingResponse

from minillm.engine.sampler import SamplingParams
from minillm.server.async_engine import AsyncEngine, EngineError, Finished
from minillm.server.detokenizer import IncrementalDetokenizer
from minillm.server.protocol import ChatCompletionRequest, CompletionRequest

log = logging.getLogger("minillm.server")


def error(status, message, kind="invalid_request_error", code=None):
    return JSONResponse(status_code=status, content={"error": {"message": message, "type": kind, "code": code}})


class Job:
    def __init__(self, server, stream, detok, kind, model):
        self.server = server
        self.stream = stream
        self.detok = detok
        self.kind = kind
        self.model = model
        self.id = ("chatcmpl-" if kind == "chat" else "cmpl-") + uuid.uuid4().hex[:24]
        self.created = int(time.time())
        self.finish = None

    async def deltas(self):
        try:
            async for item in self.stream:
                if isinstance(item, Finished):
                    self.finish = item
                    tail = self.detok.flush()
                    if tail:
                        yield tail
                    return
                delta = self.detok.add(item)
                if delta:
                    yield delta
                if self.detok.stopped:
                    self.server.engine.abort(self.stream)
        finally:
            if self.finish is None:
                self.server.engine.abort(self.stream)

    @property
    def finish_reason(self):
        if self.detok.stopped:
            return "stop"
        reason = self.finish.reason if self.finish else "abort"
        return reason if reason in ("stop", "length") else "abort"

    def usage(self):
        prompt = len(self.stream.prompt)
        completion = self.finish.completion_tokens if self.finish else 0
        return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": prompt + completion}

    def chunk(self, delta=None, finish_reason=None, first=False, usage=None):
        if self.kind == "chat":
            obj, choices = "chat.completion.chunk", []
            if usage is None:
                body = {} if delta is None else {"content": delta}
                if first:
                    body = {"role": "assistant", "content": ""}
                choices = [{"index": 0, "delta": body, "logprobs": None, "finish_reason": finish_reason}]
        else:
            obj = "text_completion"
            choices = [] if usage is not None else [
                {"index": 0, "text": delta or "", "logprobs": None, "finish_reason": finish_reason}]
        out = {"id": self.id, "object": obj, "created": self.created, "model": self.model, "choices": choices}
        if usage is not None:
            out["usage"] = usage
        return f"data: {json.dumps(out, ensure_ascii=False)}\n\n"

    def full(self, text):
        if self.kind == "chat":
            choice = {"index": 0, "message": {"role": "assistant", "content": text}, "logprobs": None,
                      "finish_reason": self.finish_reason}
            obj = "chat.completion"
        else:
            choice = {"index": 0, "text": text, "logprobs": None, "finish_reason": self.finish_reason}
            obj = "text_completion"
        return {"id": self.id, "object": obj, "created": self.created, "model": self.model,
                "choices": [choice], "usage": self.usage()}


class Server:
    def __init__(self, engine: AsyncEngine, tokenizer, model_name):
        self.engine = engine
        self.tokenizer = tokenizer
        self.model_name = model_name

    def build(self, req, prompt_ids, max_tokens, kind):
        if req.n != 1:
            return error(400, "only n=1 is supported")
        if len(prompt_ids) == 0:
            return error(400, "prompt is empty")
        room = self.engine.max_len - len(prompt_ids)
        if room < 1:
            return error(400, f"prompt has {len(prompt_ids)} tokens; the context limit is {self.engine.max_len}",
                         code="context_length_exceeded")
        if self.engine.overloaded():
            self.engine.metrics.record_rejected()
            return error(429, "server is at capacity, retry later", kind="rate_limit_error")

        params = SamplingParams(temperature=req.temperature, top_k=req.top_k, top_p=req.top_p,
                                max_tokens=min(max_tokens or room, room), seed=req.seed, ignore_eos=req.ignore_eos)
        stream = self.engine.submit(prompt_ids, params)
        detok = IncrementalDetokenizer(self.tokenizer, req.stop_list())
        return Job(self, stream, detok, kind, req.model or self.model_name)

    async def collect(self, request, job):
        async def gather():
            return "".join([d async for d in job.deltas()])

        task = asyncio.create_task(gather())
        try:
            while True:
                done, _ = await asyncio.wait({task}, timeout=0.5)
                if done:
                    break
                if await request.is_disconnected():
                    task.cancel()
                    return Response(status_code=499)
            text = task.result()
        except EngineError as exc:
            return error(500, str(exc), kind="server_error")
        return JSONResponse(job.full(text))

    def sse(self, job, include_usage):
        async def events():
            try:
                if job.kind == "chat":
                    yield job.chunk(first=True)
                async for delta in job.deltas():
                    yield job.chunk(delta)
                yield job.chunk(finish_reason=job.finish_reason)
                if include_usage:
                    yield job.chunk(usage=job.usage())
            except EngineError as exc:
                yield f"data: {json.dumps({'error': {'message': str(exc), 'type': 'server_error'}})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def create_app(engine: AsyncEngine, tokenizer, model_name="qwen2.5-0.5b-instruct", info=None, cors_origins=()):
    server = Server(engine, tokenizer, model_name)
    info = {"model": model_name, "max_len": engine.max_len, **(info or {})}
    started = time.time()

    @asynccontextmanager
    async def lifespan(app):
        engine.start()
        yield
        engine.stop()

    app = FastAPI(title="minillm", lifespan=lifespan)
    app.state.server = server
    if cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=list(cors_origins), allow_methods=["GET", "POST"],
                           allow_headers=["Content-Type", "Authorization"])

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        first = exc.errors()[0] if exc.errors() else {}
        where = ".".join(str(p) for p in first.get("loc", ()) if p != "body")
        return error(400, f"{where}: {first.get('msg', 'invalid request')}" if where else "invalid request")

    @app.get("/")
    async def root():
        return {"name": "minillm", "model": model_name,
                "endpoints": ["/v1/chat/completions", "/v1/completions", "/v1/models", "/v1/stats", "/metrics", "/health"]}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "created": 0, "owned_by": "minillm"}]}

    @app.get("/v1/stats")
    async def stats():
        return {**info, "uptime_s": round(time.time() - started, 1), **engine.snapshot()}

    @app.get("/metrics")
    async def metrics():
        return PlainTextResponse(engine.render_metrics(), media_type="text/plain; version=0.0.4")

    @app.post("/v1/chat/completions")
    async def chat(req: ChatCompletionRequest, request: Request):
        messages = [{"role": "system" if m.role == "developer" else m.role, "content": m.text()} for m in req.messages]
        prompt = tokenizer.encode_chat(messages)
        job = server.build(req, prompt, req.max_completion_tokens or req.max_tokens, "chat")
        return await dispatch(req, request, job)

    @app.post("/v1/completions")
    async def completions(req: CompletionRequest, request: Request):
        prompt = req.prompt if isinstance(req.prompt, list) else tokenizer.encode(req.prompt)
        job = server.build(req, prompt, req.max_tokens or 16, "text")
        return await dispatch(req, request, job)

    async def dispatch(req, request, job):
        if isinstance(job, Response):
            return job
        if req.stream:
            return server.sse(job, bool(req.stream_options and req.stream_options.include_usage))
        return await server.collect(request, job)

    return app


def main():
    import torch
    import uvicorn

    from minillm.engine.engine import Engine
    from minillm.model.loader import load_qwen2
    from minillm.tokenizer import Tokenizer

    ap = argparse.ArgumentParser(description="OpenAI-compatible server for minillm")
    ap.add_argument("--ckpt", default="checkpoints/qwen2.5-0.5b-instruct")
    ap.add_argument("--model-name", default="qwen2.5-0.5b-instruct")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--int8", choices=["w8a16", "w8a8"], default=None)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--kv-cache-gb", type=float, default=None)
    ap.add_argument("--max-waiting", type=int, default=256)
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--max-prefill-tokens", type=int, default=1024)
    ap.add_argument("--no-chunked-prefill", action="store_true")
    ap.add_argument("--cors-origins", default="", help="comma-separated origins allowed to call the API from a browser")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_qwen2(args.ckpt, device=device, dtype=torch.float16 if device == "cuda" else torch.float32)
    if args.int8:
        from minillm.quant.int8 import quantize_model

        quantize_model(model, args.int8)
    tok = Tokenizer(args.ckpt)
    engine = Engine(model, tok.eos_ids, max_batch=args.max_batch, max_len=args.max_len,
                    kv_cache_gb=args.kv_cache_gb, prefix_caching=not args.no_prefix_caching,
                    max_prefill_tokens=args.max_prefill_tokens, chunked_prefill=not args.no_chunked_prefill)
    engine.generate([tok.encode_chat("warm up")], SamplingParams(max_tokens=4))
    log.info("engine ready: %s", engine.stats())

    hardware = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    info = {"device": device, "hardware": hardware, "weights": args.int8 or ("fp16" if device == "cuda" else "fp32")}
    origins = [o.strip() for o in args.cors_origins.split(",") if o.strip()]
    app = create_app(AsyncEngine(engine, args.max_waiting), tok, args.model_name, info, origins)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
