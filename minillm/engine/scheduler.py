from collections import deque
from dataclasses import dataclass, field

from minillm.engine.sequence import Sequence, Status


@dataclass
class Batch:
    prefill: list[Sequence] = field(default_factory=list)
    decode: list[Sequence] = field(default_factory=list)

    def __bool__(self):
        return bool(self.prefill or self.decode)


class Scheduler:
    def __init__(self, cache, max_batch, max_prefill_tokens):
        self.cache = cache
        self.max_batch = max_batch
        self.max_prefill_tokens = max_prefill_tokens
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []

    def add(self, seq):
        if seq.max_length > self.cache.max_len:
            seq.finish("too_long")
            return
        self.waiting.append(seq)

    def has_work(self):
        return bool(self.waiting or self.running)

    def schedule(self):
        batch = Batch(decode=list(self.running))
        budget = self.max_prefill_tokens
        while self.waiting and len(self.running) + len(batch.prefill) < self.max_batch and self.cache.free:
            seq = self.waiting[0]
            if batch.prefill and len(seq.prompt) > budget:
                break
            self.waiting.popleft()
            seq.slot = self.cache.allocate()
            seq.status = Status.RUNNING
            batch.prefill.append(seq)
            budget -= len(seq.prompt)
        return batch

    def admit(self, seqs):
        self.running.extend(s for s in seqs if not s.done)
        for s in seqs:
            if s.done:
                self.cache.release(s.slot)

    def reap(self):
        alive = []
        for s in self.running:
            if s.done:
                self.cache.release(s.slot)
            else:
                alive.append(s)
        self.running = alive

    def abort(self, seq_id):
        for s in list(self.waiting):
            if s.id == seq_id:
                self.waiting.remove(s)
                s.finish("abort")
        for s in self.running:
            if s.id == seq_id:
                s.finish("abort")
        self.reap()
