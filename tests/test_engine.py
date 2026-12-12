import pytest
import torch

from minillm.engine.engine import Engine
from minillm.engine.sampler import SamplingParams
from minillm.engine.sequence import Status
from minillm.generate import generate_cached

from conftest import PROMPTS

EXTRA = ["hi", "Name three prime numbers.", "Translate 'good morning' to French."]


@pytest.fixture
def prompts(tok):
    return [tok.encode_chat(p) for p in PROMPTS + EXTRA]


def reference(model, tok, prompt, params):
    return generate_cached(model, prompt, params, tok.eos_ids)


def test_greedy_matches_single_requests_with_queueing(model, tok, prompts):
    params = SamplingParams(temperature=0.0, max_tokens=24)
    engine = Engine(model, tok.eos_ids, max_batch=3, max_len=256)
    outs = engine.generate(prompts, params)
    for p, got in zip(prompts, outs):
        assert got == reference(model, tok, p, params)
    assert engine.cache.used == 0


def test_seeded_sampling_matches_single_requests(model, tok, prompts):
    engine = Engine(model, tok.eos_ids, max_batch=4, max_len=256)
    params = [SamplingParams(temperature=0.9, top_p=0.9, max_tokens=20, seed=100 + i) for i in range(len(prompts))]
    seqs = [engine.add(p, sp) for p, sp in zip(prompts, params)]
    engine.run()
    for seq, p, sp in zip(seqs, prompts, params):
        assert seq.output == reference(model, tok, p, sp)


def test_requests_can_join_mid_flight(model, tok, prompts):
    params = SamplingParams(temperature=0.0, max_tokens=20)
    engine = Engine(model, tok.eos_ids, max_batch=8, max_len=256)
    first = [engine.add(p, params) for p in prompts[:2]]
    for _ in range(5):
        engine.step()
    late = [engine.add(p, params) for p in prompts[2:]]
    engine.run()
    for seq, p in zip(first + late, prompts):
        assert seq.output == reference(model, tok, p, params)


def test_mixed_lengths_finish_independently(model, tok, prompts):
    engine = Engine(model, tok.eos_ids, max_batch=4, max_len=256)
    lens = [1, 5, 17, 40]
    seqs = [engine.add(prompts[i], SamplingParams(max_tokens=n, ignore_eos=True)) for i, n in enumerate(lens)]
    engine.run()
    assert [len(s.output) for s in seqs] == lens
    assert all(s.finish_reason == "length" for s in seqs)
    assert engine.steps == max(lens)


def test_too_long_is_rejected(model, tok):
    engine = Engine(model, tok.eos_ids, max_batch=2, max_len=32)
    seq = engine.add(list(range(30)), SamplingParams(max_tokens=10))
    assert seq.done and seq.finish_reason == "too_long"
    assert not engine.has_work()


def test_abort_frees_slot(model, tok, prompts):
    engine = Engine(model, tok.eos_ids, max_batch=2, max_len=256)
    a = engine.add(prompts[0], SamplingParams(max_tokens=50, ignore_eos=True))
    b = engine.add(prompts[1], SamplingParams(max_tokens=50, ignore_eos=True))
    engine.step()
    engine.step()
    engine.abort(a.id)
    assert a.finish_reason == "abort" and engine.cache.used == 1
    engine.run()
    assert b.status == Status.FINISHED and len(b.output) == 50
    assert engine.cache.used == 0


def test_streaming_callback_sees_every_token(model, tok, prompts):
    seen = []
    engine = Engine(model, tok.eos_ids, max_batch=2, max_len=256)
    seq = engine.add(prompts[0], SamplingParams(max_tokens=15), on_token=seen.append)
    engine.run()
    assert seen == seq.output


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda graphs need a gpu")
def test_cuda_graph_decode_matches_eager(model, tok, prompts):
    params = SamplingParams(temperature=0.0, max_tokens=30)
    eager = Engine(model, tok.eos_ids, max_batch=4, max_len=256, cuda_graphs=False).generate(prompts, params)
    graphed = Engine(model, tok.eos_ids, max_batch=4, max_len=256, cuda_graphs=True)
    assert graphed.runner.graphed is not None
    assert graphed.generate(prompts, params) == eager
    assert graphed.cache.used == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="cuda graphs need a gpu")
def test_cuda_graph_seeded_sampling_matches_single(model, tok, prompts):
    engine = Engine(model, tok.eos_ids, max_batch=3, max_len=256, cuda_graphs=True)
    params = [SamplingParams(temperature=0.8, top_k=50, max_tokens=20, seed=i) for i in range(len(prompts))]
    seqs = [engine.add(p, sp) for p, sp in zip(prompts, params)]
    engine.run()
    for seq, p, sp in zip(seqs, prompts, params):
        assert seq.output == reference(model, tok, p, sp)


def test_slot_reuse_does_not_leak_old_kv(model, tok, prompts):
    params = SamplingParams(temperature=0.0, max_tokens=12)
    engine = Engine(model, tok.eos_ids, max_batch=1, max_len=256)
    long_first = engine.add(prompts[0], SamplingParams(max_tokens=60, ignore_eos=True))
    short_next = engine.add(prompts[3], params)
    engine.run()
    assert len(long_first.output) == 60
    assert short_next.output == reference(model, tok, prompts[3], params)
