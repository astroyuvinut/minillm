from collections import deque
from dataclasses import dataclass, field

from minillm.engine.block_manager import BlockManager
from minillm.engine.sequence import Sequence, Status


@dataclass
class Batch:
    prefill: list[Sequence] = field(default_factory=list)
    decode: list[Sequence] = field(default_factory=list)
    preempted: list[Sequence] = field(default_factory=list)
    chunks: list[int] = field(default_factory=list)

    def __bool__(self):
        return bool(self.prefill or self.decode)


class Scheduler:
    def __init__(self, blocks: BlockManager, max_batch, max_prefill_tokens, max_len, watermark=0.01, chunked=True,
                 max_prefill_seqs=None, max_prefill_keys=None):
        self.blocks = blocks
        self.chunked = chunked
        self.max_prefill_seqs = max_prefill_seqs or max_batch
        self.max_prefill_keys = max_prefill_keys
        self.max_batch = max_batch
        self.max_prefill_tokens = max_prefill_tokens
        self.max_len = max_len
        self.watermark = max(1, int(watermark * blocks.usable_blocks))
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.prefilling: list[Sequence] = []
        self.num_preemptions = 0

    def add(self, seq):
        too_long = seq.max_length > self.max_len
        too_big = self.blocks.blocks_for(seq.max_length) > self.blocks.usable_blocks - self.watermark
        if too_long or too_big:
            seq.finish("too_long")
            return
        self.waiting.append(seq)

    def has_work(self):
        return bool(self.waiting or self.running or self.prefilling)

    @property
    def num_active(self):
        return len(self.running) + len(self.prefilling)

    def schedule(self):
        batch = Batch()
        queue = list(self.running)
        while queue:
            seq = queue.pop(0)
            while not self.blocks.can_append(seq):
                if self.prefilling:
                    victim = self.prefilling.pop()
                elif queue:
                    victim = queue.pop()
                else:
                    victim = seq
                self._preempt(victim)
                batch.preempted.append(victim)
                if victim is seq:
                    break
            else:
                self.blocks.append(seq)
                batch.decode.append(seq)
        self.running = list(batch.decode)

        if batch.preempted:
            return batch

        budget = self.max_prefill_tokens
        keys = 0
        for seq in self.prefilling:
            if budget <= 0 or len(batch.prefill) >= self.max_prefill_seqs:
                break
            n = min(seq.prefill_remaining, budget)
            if batch.prefill and not self._fits_keys(keys + seq.num_computed + n):
                break
            batch.prefill.append(seq)
            batch.chunks.append(n)
            budget -= n
            keys += seq.num_computed + n

        active = self.num_active
        while (self.waiting and budget > 0 and active < self.max_batch
               and len(batch.prefill) < self.max_prefill_seqs):
            seq = self.waiting[0]
            if not self.chunked and batch.prefill and seq.length > budget:
                break
            if batch.prefill and not self._fits_keys(keys + seq.length):
                break
            if not self.blocks.can_allocate(seq, self.watermark):
                break
            self.waiting.popleft()
            seq.num_cached = self.blocks.allocate(seq)
            seq.num_computed = seq.num_cached
            seq.prefill_target = seq.length
            seq.status = Status.RUNNING
            n = min(seq.prefill_remaining, budget) if self.chunked else seq.prefill_remaining
            batch.prefill.append(seq)
            batch.chunks.append(n)
            budget -= n
            keys += seq.num_computed + n
            active += 1
        return batch

    def _fits_keys(self, keys):
        return self.max_prefill_keys is None or keys <= self.max_prefill_keys

    def _preempt(self, seq):
        self.blocks.free_seq(seq)
        seq.preempt()
        self.waiting.appendleft(seq)
        self.num_preemptions += 1

    def admit(self, seqs):
        in_flight = set(map(id, self.prefilling))
        for seq in seqs:
            if seq.done:
                self.blocks.free_seq(seq)
                if id(seq) in in_flight:
                    self.prefilling.remove(seq)
            elif seq.prefill_remaining > 0:
                if id(seq) not in in_flight:
                    self.prefilling.append(seq)
            else:
                if id(seq) in in_flight:
                    self.prefilling.remove(seq)
                self.running.append(seq)

    def reap(self):
        alive = []
        for seq in self.running:
            if seq.done:
                self.blocks.free_seq(seq)
            else:
                alive.append(seq)
        self.running = alive

    def abort(self, seq_id):
        for seq in list(self.waiting):
            if seq.id == seq_id:
                self.waiting.remove(seq)
                seq.finish("abort")
        for seq in self.running:
            if seq.id == seq_id:
                seq.finish("abort")
        for seq in list(self.prefilling):
            if seq.id == seq_id:
                seq.finish("abort")
                self.prefilling.remove(seq)
                self.blocks.free_seq(seq)
        self.reap()
