from collections import deque
from dataclasses import dataclass, field

from minillm.engine.block_manager import BlockManager
from minillm.engine.sequence import Sequence, Status


@dataclass
class Batch:
    prefill: list[Sequence] = field(default_factory=list)
    decode: list[Sequence] = field(default_factory=list)
    preempted: list[Sequence] = field(default_factory=list)

    def __bool__(self):
        return bool(self.prefill or self.decode)


class Scheduler:
    def __init__(self, blocks: BlockManager, max_batch, max_prefill_tokens, max_len, watermark=0.01):
        self.blocks = blocks
        self.max_batch = max_batch
        self.max_prefill_tokens = max_prefill_tokens
        self.max_len = max_len
        self.watermark = max(1, int(watermark * blocks.usable_blocks))
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.num_preemptions = 0

    def add(self, seq):
        too_long = seq.max_length > self.max_len
        too_big = self.blocks.blocks_for(seq.max_length) > self.blocks.usable_blocks - self.watermark
        if too_long or too_big:
            seq.finish("too_long")
            return
        self.waiting.append(seq)

    def has_work(self):
        return bool(self.waiting or self.running)

    def schedule(self):
        batch = Batch()
        queue = list(self.running)
        while queue:
            seq = queue.pop(0)
            while not self.blocks.can_append(seq):
                victim = queue.pop() if queue else seq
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
        while self.waiting and len(batch.decode) + len(batch.prefill) < self.max_batch:
            seq = self.waiting[0]
            if batch.prefill and seq.length > budget:
                break
            if not self.blocks.can_allocate(seq, self.watermark):
                break
            self.waiting.popleft()
            seq.num_cached = self.blocks.allocate(seq)
            seq.status = Status.RUNNING
            batch.prefill.append(seq)
            budget -= seq.length - seq.num_cached
        return batch

    def _preempt(self, seq):
        self.blocks.free_seq(seq)
        seq.preempt()
        self.waiting.appendleft(seq)
        self.num_preemptions += 1

    def admit(self, seqs):
        for seq in seqs:
            if seq.done:
                self.blocks.free_seq(seq)
            else:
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
        self.reap()
