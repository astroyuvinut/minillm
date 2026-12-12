import torch

from minillm.engine.sampler import SamplingParams, filter_logits, make_generator, sample


def test_zero_temperature_is_argmax():
    logits = torch.randn(4, 100)
    out = sample(logits, SamplingParams(temperature=0.0))
    assert torch.equal(out, logits.argmax(-1))


def test_top_k_one_is_argmax():
    logits = torch.randn(4, 100)
    out = sample(logits, SamplingParams(temperature=1.0, top_k=1))
    assert torch.equal(out, logits.argmax(-1))


def test_top_k_keeps_exactly_k():
    logits = torch.randn(3, 50)
    kept = torch.isfinite(filter_logits(logits, top_k=5)).sum(-1)
    assert kept.tolist() == [5, 5, 5]


def test_top_p_keeps_smallest_prefix():
    logits = torch.log(torch.tensor([[0.5, 0.3, 0.15, 0.05]]))
    assert torch.isfinite(filter_logits(logits, top_p=0.7)).tolist() == [[True, True, False, False]]
    assert torch.isfinite(filter_logits(logits, top_p=0.45)).tolist() == [[True, False, False, False]]
    assert torch.isfinite(filter_logits(logits, top_p=0.9)).tolist() == [[True, True, True, False]]


def test_top_p_works_on_unsorted_vocab():
    logits = torch.log(torch.tensor([[0.05, 0.5, 0.15, 0.3]]))
    assert torch.isfinite(filter_logits(logits, top_p=0.7)).tolist() == [[False, True, False, True]]


def test_filtered_tokens_never_sampled():
    logits = torch.zeros(1, 10)
    logits[0, 3] = 5.0
    logits[0, 7] = 5.0
    params = SamplingParams(temperature=1.0, top_k=2, seed=0)
    gen = make_generator(params, "cpu")
    picks = {sample(logits, params, gen).item() for _ in range(200)}
    assert picks <= {3, 7}


def test_seed_is_reproducible():
    logits = torch.randn(2, 1000)
    params = SamplingParams(temperature=1.0, top_p=0.95, seed=1234)
    a = [sample(logits, params, g).tolist() for g in [make_generator(params, "cpu")] for _ in range(20)]
    b = [sample(logits, params, g).tolist() for g in [make_generator(params, "cpu")] for _ in range(20)]
    assert a == b


def test_batched_filter_matches_single_row_filter():
    from minillm.engine.sampler import filter_rows

    torch.manual_seed(0)
    logits = torch.randn(6, 300)
    top_k = torch.tensor([0, 5, 50, 0, 1, 20])
    top_p = torch.tensor([1.0, 1.0, 0.9, 0.5, 1.0, 0.8])
    batched = torch.isfinite(filter_rows(logits, top_k, top_p))
    for i in range(6):
        single = torch.isfinite(filter_logits(logits[i:i + 1], int(top_k[i]), float(top_p[i])))
        assert torch.equal(batched[i:i + 1], single)
