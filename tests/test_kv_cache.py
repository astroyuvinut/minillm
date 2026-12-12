import pytest
import torch

from minillm.engine.kv_cache import KVCache
from minillm.engine.sampler import SamplingParams
from minillm.generate import generate_cached, generate_naive
from minillm.model.config import Qwen2Config

from conftest import DEVICE, PROMPTS


def new_cache(model, max_len):
    return KVCache(model.cfg, 1, max_len, DEVICE, model.embed.weight.dtype)


@torch.inference_mode()
def test_decode_logits_match_full_forward(model, tok):
    ids = torch.tensor([tok.encode_chat(PROMPTS[1])], device=DEVICE)
    full = model(ids)

    split = ids.shape[1] - 8
    cache = new_cache(model, ids.shape[1])
    steps = [model(ids[:, :split], cache=cache)[:, -1]]
    for i in range(split, ids.shape[1]):
        steps.append(model(ids[:, i:i + 1], cache=cache)[:, -1])

    expected = full[:, split - 1:]
    got = torch.stack(steps, dim=1)
    assert (got - expected).abs().max().item() < 1e-3


@torch.inference_mode()
def test_chunked_prefill_matches_single_prefill(model, tok):
    ids = torch.tensor([tok.encode_chat(PROMPTS[0])], device=DEVICE)
    full = model(ids)

    cache = new_cache(model, ids.shape[1])
    chunks = [model(c, cache=cache) for c in ids.split(7, dim=1)]
    assert (torch.cat(chunks, dim=1) - full).abs().max().item() < 1e-3


@torch.inference_mode()
def test_positions_advance(model, tok):
    ids = tok.encode_chat(PROMPTS[2])
    cache = new_cache(model, len(ids) + 4)
    model(torch.tensor([ids], device=DEVICE), cache=cache)
    assert cache.length == len(ids)
    model(torch.tensor([[ids[-1]]], device=DEVICE), cache=cache)
    assert cache.length == len(ids) + 1


@torch.inference_mode()
@pytest.mark.parametrize("prompt", PROMPTS)
def test_cached_sampling_matches_naive_with_seed(model, tok, prompt):
    ids = tok.encode_chat(prompt)
    params = SamplingParams(temperature=0.8, top_p=0.9, max_tokens=40, seed=7)
    assert generate_cached(model, ids, params, tok.eos_ids) == generate_naive(model, ids, params, tok.eos_ids)


def test_overflow_raises():
    cfg = Qwen2Config(num_hidden_layers=1)
    cache = KVCache(cfg, 1, 4, "cpu", torch.float32)
    k = torch.zeros(1, cfg.num_key_value_heads, 5, cfg.head_dim)
    with pytest.raises(RuntimeError):
        cache.update(0, k, k)


def test_kv_size_math():
    cfg = Qwen2Config()
    assert cfg.kv_bytes_per_token(2) == 12288
    cache = KVCache(Qwen2Config(), 1, 100, "meta", torch.float16)
    assert cache.nbytes == 100 * 12288
