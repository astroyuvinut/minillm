import pytest
import torch

from minillm.engine.sampler import SamplingParams
from minillm.generate import generate_cached, generate_naive
from minillm.model.loader import load_qwen2

from conftest import CKPT, DEVICE, PROMPTS


def capture(layers):
    outs = []

    def hook(_, __, output):
        outs.append(output[0] if isinstance(output, tuple) else output)

    handles = [layer.register_forward_hook(hook) for layer in layers]
    return outs, handles


def param_count(m):
    seen, total = set(), 0
    for p in m.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            total += p.numel()
    return total


def test_same_param_count(model, hf_model):
    assert param_count(model) == param_count(hf_model)


def test_lm_head_is_tied(model):
    assert model.lm_head.weight.data_ptr() == model.embed.weight.data_ptr()


@torch.inference_mode()
@pytest.mark.parametrize("prompt", PROMPTS)
def test_every_layer_matches_hf_fp32(model, hf_model, tok, prompt):
    ids = torch.tensor([tok.encode_chat(prompt)], device=DEVICE)

    ours, h1 = capture(model.blocks)
    theirs, h2 = capture(hf_model.model.layers)
    try:
        logits = model(ids)
        ref = hf_model(ids).logits
    finally:
        for h in h1 + h2:
            h.remove()

    assert len(ours) == len(theirs) == model.cfg.num_hidden_layers
    for i, (a, b) in enumerate(zip(ours, theirs)):
        diff = (a - b).abs().max().item()
        assert diff < 1e-3 * max(1.0, b.abs().max().item()), f"layer {i} diverges, max diff {diff}"

    assert (logits - ref).abs().max().item() < 1e-3
    assert torch.equal(logits.argmax(-1), ref.argmax(-1))


@torch.inference_mode()
@pytest.mark.skipif(DEVICE != "cuda", reason="fp16 check needs a gpu")
def test_fp16_error_is_no_worse_than_hf_fp16(hf_model, tok):
    from transformers import AutoModelForCausalLM

    ours = load_qwen2(CKPT, device="cuda", dtype=torch.float16)
    hf16 = AutoModelForCausalLM.from_pretrained(CKPT, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()

    for prompt in PROMPTS:
        ids = torch.tensor([tok.encode_chat(prompt)], device="cuda")
        truth = hf_model(ids).logits
        our_err = (ours(ids).float() - truth).abs()
        hf_err = (hf16(ids).logits.float() - truth).abs()
        assert our_err.mean() < 1.5 * hf_err.mean()
        assert our_err.max() < 2 * hf_err.max() + 0.05
        assert (ours(ids).argmax(-1) == truth.argmax(-1)).float().mean() > 0.97

    del ours, hf16
    torch.cuda.empty_cache()


@torch.inference_mode()
@pytest.mark.parametrize("prompt", PROMPTS)
def test_greedy_text_matches_hf(model, hf_model, tok, prompt):
    ids = tok.encode_chat(prompt)
    params = SamplingParams(temperature=0.0, max_tokens=50)

    ref = hf_model.generate(
        torch.tensor([ids], device=DEVICE),
        attention_mask=torch.ones(1, len(ids), dtype=torch.long, device=DEVICE),
        max_new_tokens=50,
        do_sample=False,
        repetition_penalty=1.0,
        temperature=None,
        top_p=None,
        top_k=None,
    )[0, len(ids):].tolist()

    naive = generate_naive(model, ids, params, tok.eos_ids)
    cached = generate_cached(model, ids, params, tok.eos_ids)

    assert naive == ref, f"\nours: {tok.decode(naive)!r}\nhf:   {tok.decode(ref)!r}"
    assert cached == ref
