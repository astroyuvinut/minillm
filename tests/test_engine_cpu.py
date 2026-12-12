import random

import pytest
import torch

from minillm.engine.engine import Engine
from minillm.engine.sampler import SamplingParams
from minillm.generate import generate_cached
from minillm.model.config import Qwen2Config
from minillm.model.qwen2 import Qwen2

EOS = 3


@pytest.fixture(scope="module")
def tiny():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=257, hidden_size=64, intermediate_size=160, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    model = Qwen2(cfg).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.fill_(1.0)
            else:
                p.normal_(0.0, 0.3)
    return model


@pytest.fixture(scope="module")
def prompts():
    rng = random.Random(0)
    return [[rng.randrange(4, 257) for _ in range(rng.randint(5, 70))] for _ in range(9)]


def reference(model, prompt, params):
    return generate_cached(model, prompt, params, {EOS})


def engine(model, **kw):
    kw.setdefault("max_len", 256)
    kw.setdefault("max_batch", 4)
    kw.setdefault("cuda_graphs", False)
    return Engine(model, {EOS}, **kw)


def run_checked(eng):
    while eng.has_work():
        eng.step()
        eng.blocks.check()
    assert eng.blocks.num_used == 0


def check_all(model, eng, prompts, params):
    params = params if isinstance(params, list) else [params] * len(prompts)
    seqs = [eng.add(p, sp) for p, sp in zip(prompts, params)]
    run_checked(eng)
    for seq, p, sp in zip(seqs, prompts, params):
        assert seq.output == reference(model, p, sp)
    return seqs


def test_batched_greedy_matches_single(tiny, prompts):
    check_all(tiny, engine(tiny), prompts, SamplingParams(temperature=0.0, max_tokens=24))


def test_seeded_sampling_matches_single(tiny, prompts):
    params = [SamplingParams(temperature=0.9, top_k=40, top_p=0.95, max_tokens=20, seed=i) for i in range(len(prompts))]
    check_all(tiny, engine(tiny), prompts, params)


@pytest.mark.parametrize("budget", [5, 16, 33])
def test_chunked_prefill_matches_single(tiny, prompts, budget):
    eng = engine(tiny, max_prefill_tokens=budget, prefix_caching=False)
    check_all(tiny, eng, prompts, SamplingParams(temperature=0.0, max_tokens=12))
    assert eng.prefill_tokens == sum(map(len, prompts))


def test_preemption_matches_single(tiny, prompts):
    eng = engine(tiny, num_blocks=14, prefix_caching=False)
    check_all(tiny, eng, prompts, SamplingParams(temperature=0.0, max_tokens=40, ignore_eos=True))
    assert eng.scheduler.num_preemptions > 0


def test_prefix_cache_hits_match_single(tiny):
    rng = random.Random(1)
    shared = [rng.randrange(4, 257) for _ in range(80)]
    prompts = [shared + [rng.randrange(4, 257) for _ in range(rng.randint(1, 20))] for _ in range(6)]
    eng = engine(tiny)
    params = SamplingParams(temperature=0.0, max_tokens=10)
    first = check_all(tiny, eng, prompts[:1], params)
    rest = check_all(tiny, eng, prompts[1:], params)
    assert all(s.num_cached >= 64 for s in rest)
    assert eng.blocks.prefix_hit_rate > 0.5
    assert first[0].num_cached == 0


def test_reserve_full_matches_single(tiny, prompts):
    check_all(tiny, engine(tiny, reserve_full=True, num_blocks=40), prompts,
              SamplingParams(temperature=0.0, max_tokens=16))
