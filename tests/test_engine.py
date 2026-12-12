import pytest
import torch

from minillm.engine.engine import Engine
from minillm.engine.sampler import SamplingParams
from minillm.engine.sequence import Status
from minillm.generate import generate_cached

from conftest import PROMPTS

EXTRA = ["hi", "Name three prime numbers.", "Translate 'good morning' to French."]
SYSTEM = ("You are a careful assistant. Answer in plain English, keep answers short, "
          "and say when you are not sure. Do not invent facts. ") * 3

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a gpu")


@pytest.fixture
def prompts(tok):
    return [tok.encode_chat(p) for p in PROMPTS + EXTRA]


def reference(model, tok, prompt, params):
    return generate_cached(model, prompt, params, tok.eos_ids)


def make(model, tok, **kw):
    kw.setdefault("max_len", 256)
    kw.setdefault("cuda_graphs", False)
    return Engine(model, tok.eos_ids, **kw)


def run_checked(engine):
    while engine.has_work():
        engine.step()
        engine.blocks.check()


def test_greedy_matches_single_requests_with_queueing(model, tok, prompts):
    params = SamplingParams(temperature=0.0, max_tokens=24)
    engine = make(model, tok, max_batch=3)
    seqs = [engine.add(p, params) for p in prompts]
    run_checked(engine)
    for seq, p in zip(seqs, prompts):
        assert seq.output == reference(model, tok, p, params)
    assert engine.blocks.num_used == 0


def test_seeded_sampling_matches_single_requests(model, tok, prompts):
    engine = make(model, tok, max_batch=4)
    params = [SamplingParams(temperature=0.9, top_p=0.9, max_tokens=20, seed=100 + i) for i in range(len(prompts))]
    seqs = [engine.add(p, sp) for p, sp in zip(prompts, params)]
    engine.run()
    for seq, p, sp in zip(seqs, prompts, params):
        assert seq.output == reference(model, tok, p, sp)


def test_unseeded_sampling_runs_and_respects_top_k(model, tok, prompts):
    engine = make(model, tok, max_batch=6)
    params = SamplingParams(temperature=1.0, top_k=1, max_tokens=12)
    outs = engine.generate(prompts, params)
    greedy = SamplingParams(temperature=0.0, max_tokens=12)
    assert outs == [reference(model, tok, p, greedy) for p in prompts]


def test_requests_can_join_mid_flight(model, tok, prompts):
    params = SamplingParams(temperature=0.0, max_tokens=20)
    engine = make(model, tok, max_batch=8)
    first = [engine.add(p, params) for p in prompts[:2]]
    for _ in range(5):
        engine.step()
    late = [engine.add(p, params) for p in prompts[2:]]
    engine.run()
    for seq, p in zip(first + late, prompts):
        assert seq.output == reference(model, tok, p, params)


def test_mixed_lengths_finish_independently(model, tok, prompts):
    engine = make(model, tok, max_batch=4)
    lens = [1, 5, 17, 40]
    seqs = [engine.add(prompts[i], SamplingParams(max_tokens=n, ignore_eos=True)) for i, n in enumerate(lens)]
    engine.run()
    assert [len(s.output) for s in seqs] == lens
    assert all(s.finish_reason == "length" for s in seqs)
    assert engine.steps == max(lens)


def test_too_long_is_rejected(model, tok):
    engine = make(model, tok, max_batch=2, max_len=32)
    seq = engine.add(list(range(30)), SamplingParams(max_tokens=10))
    assert seq.done and seq.finish_reason == "too_long"
    assert not engine.has_work()


def test_abort_frees_blocks(model, tok, prompts):
    engine = make(model, tok, max_batch=2, prefix_caching=False)
    a = engine.add(prompts[0], SamplingParams(max_tokens=50, ignore_eos=True))
    b = engine.add(prompts[1], SamplingParams(max_tokens=50, ignore_eos=True))
    engine.step()
    engine.step()
    used_by_a = len(engine.blocks.table(a))
    before = engine.blocks.num_used
    engine.abort(a.id)
    assert a.finish_reason == "abort"
    assert engine.blocks.num_used == before - used_by_a
    engine.run()
    assert b.status == Status.FINISHED and len(b.output) == 50
    assert engine.blocks.num_used == 0


def test_streaming_callback_sees_every_token(model, tok, prompts):
    seen = []
    engine = make(model, tok, max_batch=2)
    seq = engine.add(prompts[0], SamplingParams(max_tokens=15), on_token=seen.append)
    engine.run()
    assert seen == seq.output


def test_block_reuse_does_not_leak_old_kv(model, tok, prompts):
    params = SamplingParams(temperature=0.0, max_tokens=12)
    engine = make(model, tok, max_batch=1, prefix_caching=False)
    long_first = engine.add(prompts[0], SamplingParams(max_tokens=60, ignore_eos=True))
    short_next = engine.add(prompts[3], params)
    engine.run()
    assert len(long_first.output) == 60
    assert short_next.output == reference(model, tok, prompts[3], params)


def test_preemption_under_memory_pressure_keeps_outputs_exact(model, tok, prompts):
    params = SamplingParams(temperature=0.0, max_tokens=48, ignore_eos=True)
    need = max(-(-(len(p) + 48) // 16) for p in prompts[:4])
    engine = make(model, tok, max_batch=4, num_blocks=need * 2 + 2, prefix_caching=False)
    seqs = [engine.add(p, params) for p in prompts[:4]]
    run_checked(engine)
    assert engine.scheduler.num_preemptions > 0
    for seq, p in zip(seqs, prompts[:4]):
        assert seq.output == reference(model, tok, p, params)


def test_prefix_cache_hits_and_outputs_match(model, tok):
    params = SamplingParams(temperature=0.0, max_tokens=16)
    questions = ["What is 2+2?", "Name a color.", "Say hello in Spanish.", "What is the capital of Japan?"]
    prompts = [tok.encode_chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}])
               for q in questions]
    engine = make(model, tok, max_batch=4)
    first = engine.add(prompts[0], params)
    engine.run()
    rest = [engine.add(p, params) for p in prompts[1:]]
    run_checked(engine)

    assert all(s.num_cached > 0 for s in rest)
    assert engine.blocks.prefix_hit_rate > 0.4
    for seq, p in zip([first] + rest, prompts):
        assert seq.output == reference(model, tok, p, params)


def test_same_prompt_twice_hits_cache_but_recomputes_last_block(model, tok, prompts):
    params = SamplingParams(temperature=0.0, max_tokens=10)
    engine = make(model, tok, max_batch=2)
    a = engine.add(prompts[0], params)
    engine.run()
    b = engine.add(prompts[0], params)
    engine.run()
    assert 0 < b.num_cached < len(prompts[0])
    assert a.output == b.output


def test_reserve_full_admits_fewer_requests(model, tok, prompts):
    params = SamplingParams(max_tokens=200, ignore_eos=True)
    stats = {}
    for reserve in (True, False):
        engine = make(model, tok, max_batch=8, num_blocks=60, max_len=512, reserve_full=reserve,
                      prefix_caching=False)
        for p in prompts:
            engine.add(p, params)
        for _ in range(3):
            engine.step()
        stats[reserve] = len(engine.scheduler.running)
    assert stats[False] > stats[True]


@pytest.mark.parametrize("budget", [7, 16, 50])
def test_chunked_prefill_matches_single_requests(model, tok, prompts, budget):
    params = SamplingParams(temperature=0.0, max_tokens=16)
    engine = make(model, tok, max_batch=4, max_prefill_tokens=budget, prefix_caching=False)
    seqs = [engine.add(p, params) for p in prompts]
    run_checked(engine)
    total = sum(len(p) for p in prompts)
    assert engine.prefill_tokens == total
    assert engine.prefill_steps >= -(-total // budget)
    for seq, p in zip(seqs, prompts):
        assert seq.output == reference(model, tok, p, params)


def test_chunked_prefill_keeps_decode_running(model, tok, prompts):
    params = SamplingParams(temperature=0.0, max_tokens=30, ignore_eos=True)
    engine = make(model, tok, max_batch=4, max_prefill_tokens=8)
    first = engine.add(prompts[0], params)
    while not first.output:
        engine.step()
    late = engine.add(prompts[1] * 3, params)
    produced_during_prefill = 0
    while not late.output:
        before = len(first.output)
        engine.step()
        produced_during_prefill += len(first.output) - before
    assert produced_during_prefill >= 10
    run_checked(engine)
    assert late.output == reference(model, tok, prompts[1] * 3, params)


def test_chunked_prefill_with_prefix_cache_and_seeds(model, tok):
    questions = ["What is 2+2?", "Name a color.", "Say hello in Spanish."]
    prompts = [tok.encode_chat([{"role": "system", "content": SYSTEM}, {"role": "user", "content": q}])
               for q in questions]
    params = [SamplingParams(temperature=0.8, top_p=0.9, max_tokens=16, seed=7 + i) for i in range(3)]
    engine = make(model, tok, max_batch=4, max_prefill_tokens=24)
    first = engine.add(prompts[0], params[0])
    engine.run()
    rest = [engine.add(p, sp) for p, sp in zip(prompts[1:], params[1:])]
    run_checked(engine)
    assert all(s.num_cached > 0 for s in rest)
    for seq, p, sp in zip([first] + rest, prompts, params):
        assert seq.output == reference(model, tok, p, sp)


def test_chunked_prefill_under_preemption(model, tok, prompts):
    params = SamplingParams(temperature=0.0, max_tokens=48, ignore_eos=True)
    need = max(-(-(len(p) + 48) // 16) for p in prompts[:4])
    engine = make(model, tok, max_batch=4, num_blocks=need * 2 + 2, prefix_caching=False, max_prefill_tokens=20)
    seqs = [engine.add(p, params) for p in prompts[:4]]
    run_checked(engine)
    assert engine.scheduler.num_preemptions > 0
    for seq, p in zip(seqs, prompts[:4]):
        assert seq.output == reference(model, tok, p, params)


def test_unchunked_mode_still_exact(model, tok, prompts):
    params = SamplingParams(temperature=0.0, max_tokens=16)
    engine = make(model, tok, max_batch=4, max_prefill_tokens=40, chunked_prefill=False)
    seqs = [engine.add(p, params) for p in prompts]
    run_checked(engine)
    for seq, p in zip(seqs, prompts):
        assert seq.output == reference(model, tok, p, params)


def test_abort_during_chunked_prefill_frees_blocks(model, tok, prompts):
    engine = make(model, tok, max_batch=2, max_prefill_tokens=8, prefix_caching=False)
    seq = engine.add(prompts[0] * 2, SamplingParams(max_tokens=8))
    engine.step()
    assert seq.prefill_remaining > 0 and engine.blocks.num_used > 0
    engine.abort(seq.id)
    assert engine.blocks.num_used == 0 and not engine.has_work()


@GPU
def test_cuda_graph_decode_matches_eager(model, tok, prompts):
    params = SamplingParams(temperature=0.0, max_tokens=30)
    eager = make(model, tok, max_batch=4).generate(prompts, params)
    graphed = Engine(model, tok.eos_ids, max_batch=4, max_len=256, cuda_graphs=True)
    assert graphed.runner.graphs
    assert graphed.generate(prompts, params) == eager
    assert graphed.blocks.num_used == 0


@GPU
def test_cuda_graph_seeded_sampling_matches_single(model, tok, prompts):
    engine = Engine(model, tok.eos_ids, max_batch=3, max_len=256, cuda_graphs=True)
    params = [SamplingParams(temperature=0.8, top_k=50, max_tokens=20, seed=i) for i in range(len(prompts))]
    seqs = [engine.add(p, sp) for p, sp in zip(prompts, params)]
    engine.run()
    for seq, p, sp in zip(seqs, prompts, params):
        assert seq.output == reference(model, tok, p, sp)


@GPU
def test_cuda_graph_with_preemption(model, tok, prompts):
    params = SamplingParams(temperature=0.0, max_tokens=40, ignore_eos=True)
    need = max(-(-(len(p) + 40) // 16) for p in prompts[:4])
    engine = Engine(model, tok.eos_ids, max_batch=4, max_len=256, cuda_graphs=True, num_blocks=need * 2 + 2,
                    prefix_caching=False)
    seqs = [engine.add(p, params) for p in prompts[:4]]
    run_checked(engine)
    assert engine.scheduler.num_preemptions > 0
    for seq, p in zip(seqs, prompts[:4]):
        assert seq.output == reference(model, tok, p, params)


@GPU
def test_cuda_graph_chunked_prefill_matches_reference(model, tok, prompts):
    params = SamplingParams(temperature=0.0, max_tokens=20)
    long_prompts = prompts + [prompts[1] * 3, prompts[2] * 4]
    engine = Engine(model, tok.eos_ids, max_batch=8, max_len=256, cuda_graphs=True, max_prefill_tokens=48,
                    max_prefill_seqs=4, prefix_caching=False)
    assert engine.runner.prefill_graphs
    seqs = [engine.add(p, params) for p in long_prompts]
    run_checked(engine)
    assert engine.prefill_steps >= sum(map(len, long_prompts)) // 48
    for seq, p in zip(seqs, long_prompts):
        assert seq.output == reference(model, tok, p, params)
