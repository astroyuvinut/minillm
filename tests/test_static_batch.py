import torch

from minillm.engine.sampler import SamplingParams
from minillm.engine.static_batch import left_pad, prefill_mask, generate_static
from minillm.generate import generate_cached

from conftest import DEVICE, PROMPTS


def test_left_pad_positions():
    ids, valid, pos = left_pad([[5, 6, 7], [9]], pad_id=0, device="cpu")
    assert ids.tolist() == [[5, 6, 7], [0, 0, 9]]
    assert valid.tolist() == [[True, True, True], [False, False, True]]
    assert pos[0].tolist() == [0, 1, 2]
    assert pos[1, -1].item() == 0


def test_prefill_mask_never_sees_padding():
    _, valid, _ = left_pad([[1, 2, 3], [4]], pad_id=0, device="cpu")
    m = prefill_mask(valid)[:, 0]
    assert m[1, 2].tolist() == [False, False, True]
    assert m[0].tolist() == torch.ones(3, 3, dtype=torch.bool).tril().tolist()
    assert m.any(-1).all()


@torch.inference_mode()
def test_batched_greedy_matches_one_by_one(model, tok):
    prompts = [tok.encode_chat(p) for p in PROMPTS + ["hi"]]
    params = SamplingParams(temperature=0.0, max_tokens=30)
    batched = generate_static(model, prompts, params, tok.eos_ids, pad_id=tok.tok.pad_token_id or 0)
    for p, got in zip(prompts, batched):
        assert got == generate_cached(model, p, params, tok.eos_ids)
