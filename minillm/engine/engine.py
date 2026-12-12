from dataclasses import dataclass

import torch

from minillm.engine.block_manager import BlockManager
from minillm.engine.model_runner import ModelRunner
from minillm.engine.paged_cache import PagedKVCache
from minillm.engine.sampler import SamplingParams, make_generator
from minillm.engine.scheduler import Scheduler
from minillm.engine.sequence import Sequence


@dataclass
class EngineConfig:
    max_batch: int = 32
    max_len: int = 2048
    max_prefill_tokens: int = 512
    max_prefill_seqs: int = 16
    chunked_prefill: bool = True
    block_size: int = 16
    num_blocks: int | None = None
    kv_cache_gb: float | None = None
    gpu_memory_fraction: float = 0.6
    prefix_caching: bool = True
    reserve_full: bool = False
    cuda_graphs: bool | None = None
    fused_attention: bool | None = None


def plan_num_blocks(model, cfg: EngineConfig):
    if cfg.num_blocks is not None:
        return cfg.num_blocks
    dtype = model.dtype
    per_block = PagedKVCache.bytes_per_block(model.cfg, cfg.block_size, dtype)
    if cfg.kv_cache_gb is not None:
        budget = cfg.kv_cache_gb * 2**30
    elif model.device.type == "cuda":
        free, _ = torch.cuda.mem_get_info()
        budget = free * cfg.gpu_memory_fraction
    else:
        budget = per_block * (cfg.max_batch * -(-cfg.max_len // cfg.block_size) + 1)
    return int(budget // per_block)


class Engine:
    def __init__(self, model, eos_ids=(), config: EngineConfig | None = None, **overrides):
        cfg = config or EngineConfig()
        for k, v in overrides.items():
            setattr(cfg, k, v)
        if cfg.cuda_graphs is None:
            cfg.cuda_graphs = model.device.type == "cuda"
        self.cfg = cfg
        self.model = model
        self.eos_ids = set(eos_ids)
        self.device = model.device

        num_blocks = plan_num_blocks(model, cfg)
        self.cache = PagedKVCache(model.cfg, num_blocks, cfg.block_size, self.device, model.dtype)
        self.blocks = BlockManager(num_blocks, cfg.block_size, cfg.prefix_caching, cfg.reserve_full)
        max_keys = 2 * cfg.max_len
        self.scheduler = Scheduler(self.blocks, cfg.max_batch, cfg.max_prefill_tokens, cfg.max_len,
                                   chunked=cfg.chunked_prefill, max_prefill_seqs=cfg.max_prefill_seqs,
                                   max_prefill_keys=max_keys)
        self.runner = ModelRunner(model, self.cache, self.blocks, cfg.max_batch, cfg.max_len, cfg.cuda_graphs,
                                  max_prefill_tokens=cfg.max_prefill_tokens, max_prefill_seqs=cfg.max_prefill_seqs,
                                  max_prefill_keys=max_keys, fused_attention=cfg.fused_attention)

        self.steps = 0
        self.prefill_steps = 0
        self.prefill_tokens = 0
        self.peak_running = 0
        self.decode_rows = 0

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
            return batch

        if batch.decode:
            logits = self.runner.decode(batch.decode)
            for seq, tok in zip(batch.decode, self.runner.sample(batch.decode, logits)):
                seq.append(tok, self.eos_ids)
            self.decode_rows += len(batch.decode)

        if batch.prefill:
            logits = self.runner.prefill(batch.prefill, batch.chunks)
            ready = []
            for i, (seq, n) in enumerate(zip(batch.prefill, batch.chunks)):
                seq.num_computed += n
                if seq.prefill_remaining == 0:
                    self.blocks.commit(seq)
                    ready.append(i)
            if ready:
                seqs = [batch.prefill[i] for i in ready]
                rows = logits if len(ready) == len(batch.prefill) else logits[ready]
                for seq, tok in zip(seqs, self.runner.sample(seqs, rows)):
                    seq.append(tok, self.eos_ids)
            self.prefill_steps += 1
            self.prefill_tokens += sum(batch.chunks)

        self.scheduler.reap()
        self.scheduler.admit(batch.prefill)
        self.peak_running = max(self.peak_running, self.scheduler.num_active)
        self.steps += 1
        return batch

    def run(self):
        while self.has_work():
            self.step()

    def generate(self, prompts, params: SamplingParams | None = None):
        seqs = [self.add(p, params) for p in prompts]
        self.run()
        return [s.output for s in seqs]

    def stats(self):
        return {
            "steps": self.steps,
            "prefill_steps": self.prefill_steps,
            "prefill_tokens": self.prefill_tokens,
            "preemptions": self.scheduler.num_preemptions,
            "peak_running": self.peak_running,
            "kv_blocks": self.blocks.usable_blocks,
            "kv_blocks_used": self.blocks.num_used,
            "kv_cache_mb": self.cache.nbytes / 2**20,
            "prefix_hit_rate": self.blocks.prefix_hit_rate,
        }
