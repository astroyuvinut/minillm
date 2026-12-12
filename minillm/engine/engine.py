import torch

from minillm.engine.model_runner import ModelRunner
from minillm.engine.sampler import SamplingParams, make_generator
from minillm.engine.scheduler import Scheduler
from minillm.engine.sequence import Sequence
from minillm.engine.slot_cache import SlotCache


class Engine:
    def __init__(self, model, eos_ids=(), max_batch=32, max_len=2048, max_prefill_tokens=4096, cuda_graphs=None):
        self.model = model
        self.eos_ids = set(eos_ids)
        self.device = model.embed.weight.device
        if cuda_graphs is None:
            cuda_graphs = self.device.type == "cuda"
        self.cache = SlotCache(model.cfg, max_batch, max_len, self.device, model.embed.weight.dtype)
        self.scheduler = Scheduler(self.cache, max_batch, max_prefill_tokens)
        self.runner = ModelRunner(model, self.cache, cuda_graphs=cuda_graphs)
        self.steps = 0

    def add(self, prompt, params: SamplingParams | None = None, on_token=None):
        params = params or SamplingParams()
        seq = Sequence(prompt=list(prompt), params=params, on_token=on_token)
        seq.generator = make_generator(params, self.device)
        self.scheduler.add(seq)
        return seq

    def abort(self, seq_id):
        self.scheduler.abort(seq_id)

    def has_work(self):
        return self.scheduler.has_work()

    def step(self):
        batch = self.scheduler.schedule()
        if not batch:
            return

        if batch.decode:
            logits = self.runner.decode(batch.decode)
            for seq, tok in zip(batch.decode, self.runner.sample(batch.decode, logits)):
                seq.append(tok, self.eos_ids)

        for seq in batch.prefill:
            logits = self.runner.prefill(seq)
            seq.append(self.runner.sample([seq], logits)[0], self.eos_ids)

        self.scheduler.reap()
        self.scheduler.admit(batch.prefill)
        self.steps += 1

    def run(self):
        while self.has_work():
            self.step()

    def generate(self, prompts, params: SamplingParams | None = None):
        seqs = [self.add(p, params) for p in prompts]
        self.run()
        return [s.output for s in seqs]
