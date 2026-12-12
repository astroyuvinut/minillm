import itertools
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable

import torch

from minillm.engine.sampler import SamplingParams

_ids = itertools.count()


class Status(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    FINISHED = "finished"


@dataclass(eq=False)
class Sequence:
    prompt: list[int]
    params: SamplingParams
    on_token: Callable[[int], None] | None = None
    id: int = field(default_factory=lambda: next(_ids))
    output: list[int] = field(default_factory=list)
    status: Status = Status.WAITING
    finish_reason: str | None = None
    generator: torch.Generator | None = None
    num_cached: int = 0
    num_computed: int = 0
    prefill_target: int = 0
    preemptions: int = 0
    arrived: float = field(default_factory=time.perf_counter)
    first_token_at: float | None = None
    finished_at: float | None = None

    @property
    def all_tokens(self):
        return self.prompt + self.output

    @property
    def length(self):
        return len(self.prompt) + len(self.output)

    @property
    def last_token(self):
        return self.output[-1] if self.output else self.prompt[-1]

    @property
    def max_length(self):
        return len(self.prompt) + self.params.max_tokens

    @property
    def done(self):
        return self.status == Status.FINISHED

    def append(self, tok, eos_ids):
        now = time.perf_counter()
        if self.first_token_at is None:
            self.first_token_at = now
        self.output.append(tok)
        if self.on_token:
            self.on_token(tok)
        if tok in eos_ids and not self.params.ignore_eos:
            self.finish("stop", now)
        elif len(self.output) >= self.params.max_tokens:
            self.finish("length", now)

    def finish(self, reason, now=None):
        self.status = Status.FINISHED
        self.finish_reason = reason
        self.finished_at = now or time.perf_counter()

    @property
    def prefill_remaining(self):
        return self.prefill_target - self.num_computed

    def preempt(self):
        self.status = Status.WAITING
        self.num_cached = 0
        self.num_computed = 0
        self.prefill_target = 0
        self.preemptions += 1

    @property
    def ttft(self):
        return None if self.first_token_at is None else self.first_token_at - self.arrived
