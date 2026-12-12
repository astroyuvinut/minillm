import asyncio
import logging
import queue
import threading
from dataclasses import dataclass

from minillm.engine.engine import Engine
from minillm.server.metrics import Metrics

log = logging.getLogger("minillm.engine")


@dataclass
class Finished:
    reason: str
    prompt_tokens: int
    completion_tokens: int


class EngineError(RuntimeError):
    pass


class RequestStream:
    def __init__(self, loop, prompt, params, outbox):
        self.loop = loop
        self.prompt = prompt
        self.params = params
        self.queue = asyncio.Queue()
        self.seq = None
        self.cancelled = False
        self.closed = False
        self.outbox = outbox

    def push(self, item):
        self.outbox.append((self, item))

    def __aiter__(self):
        return self

    async def __anext__(self):
        if self.closed:
            raise StopAsyncIteration
        item = await self.queue.get()
        if isinstance(item, Finished):
            self.closed = True
        elif isinstance(item, Exception):
            self.closed = True
            raise item
        return item


def _deliver(batch):
    for stream, item in batch:
        stream.queue.put_nowait(item)


class AsyncEngine:
    def __init__(self, engine: Engine, max_waiting=256):
        self.engine = engine
        self.max_waiting = max_waiting
        self.metrics = Metrics()
        self._incoming = queue.SimpleQueue()
        self._aborts = queue.SimpleQueue()
        self._active = {}
        self._outbox = []
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = None

    @property
    def max_len(self):
        return self.engine.cfg.max_len

    def start(self):
        if self._thread is None:
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="minillm-engine", daemon=True)
            self._thread.start()

    def stop(self):
        if self._thread is not None:
            self._stop.set()
            self._wake.set()
            self._thread.join()
            self._thread = None

    @property
    def num_waiting(self):
        return len(self.engine.scheduler.waiting) + self._incoming.qsize()

    @property
    def num_running(self):
        return len(self.engine.scheduler.running)

    def overloaded(self):
        return self.num_waiting >= self.max_waiting

    def submit(self, prompt, params):
        stream = RequestStream(asyncio.get_running_loop(), list(prompt), params, self._outbox)
        self._incoming.put(stream)
        self._wake.set()
        return stream

    def abort(self, stream):
        if not stream.closed and not stream.cancelled:
            stream.cancelled = True
            self._aborts.put(stream)
            self._wake.set()

    def snapshot(self):
        stats = self.engine.stats()
        return {
            **self.metrics.snapshot(),
            "running": self.num_running,
            "waiting": self.num_waiting,
            "kv_blocks": stats["kv_blocks"],
            "kv_blocks_used": stats["kv_blocks_used"],
            "kv_block_size": self.engine.cfg.block_size,
            "prefix_hit_rate": stats["prefix_hit_rate"],
            "preemptions": stats["preemptions"],
            "engine_steps": stats["steps"],
        }

    def render_metrics(self):
        return self.metrics.render(self.engine.stats(), self.num_running, self.num_waiting)

    def _loop(self):
        while not self._stop.is_set():
            self._wake.clear()
            self._drain()
            if not self.engine.has_work():
                self._wake.wait(0.05)
                continue
            try:
                self.engine.step()
            except Exception as exc:
                log.exception("engine step failed")
                self._fail_all(exc)
                continue
            self._finish_done()
        self._fail_all(EngineError("engine stopped"))
        self._flush()

    def _flush(self):
        if not self._outbox:
            return
        items, self._outbox[:] = list(self._outbox), []
        by_loop = {}
        for stream, item in items:
            by_loop.setdefault(stream.loop, []).append((stream, item))
        for loop, batch in by_loop.items():
            try:
                loop.call_soon_threadsafe(_deliver, batch)
            except RuntimeError:
                pass

    def _drain(self):
        while True:
            try:
                stream = self._incoming.get_nowait()
            except queue.Empty:
                break
            if stream.cancelled:
                stream.push(Finished("abort", len(stream.prompt), 0))
                continue
            stream.seq = self.engine.add(stream.prompt, stream.params, on_token=stream.push)
            self._active[stream.seq.id] = stream
        while True:
            try:
                stream = self._aborts.get_nowait()
            except queue.Empty:
                break
            if stream.seq is not None and not stream.seq.done:
                self.engine.abort(stream.seq.id)
        self._finish_done()

    def _finish_done(self):
        for seq_id, stream in list(self._active.items()):
            seq = stream.seq
            if seq.done:
                del self._active[seq_id]
                self.metrics.record_finished(seq)
                stream.push(Finished(seq.finish_reason, len(seq.prompt), len(seq.output)))
        self._flush()

    def _fail_all(self, exc):
        for seq_id, stream in list(self._active.items()):
            if not stream.seq.done:
                self.engine.abort(seq_id)
            stream.push(EngineError(str(exc)))
        self._active.clear()
