import pytest
import torch
import torch.nn as nn

from minillm.engine.engine import Engine
from minillm.engine.sampler import SamplingParams
from minillm.model.loader import load_qwen2
from minillm.quant import int8
from minillm.quant.int8 import Int8Linear, quantize_model, quantize_per_channel, weight_bytes

from conftest import CKPT, PROMPTS

GPU = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a gpu")


def test_per_channel_roundtrip_error_is_bounded():
    torch.manual_seed(0)
    w = torch.randn(64, 128) * torch.linspace(0.01, 2.0, 64)[:, None]
    q, scale = quantize_per_channel(w)
    assert q.dtype == torch.int8 and q.abs().max() <= 127
    err = (q.float() * scale[:, None] - w).abs()
    assert torch.all(err <= scale[:, None] / 2 + 1e-6)


def test_zero_rows_do_not_produce_nans():
    w = torch.zeros(4, 16)
    w[1] = 1.0
    q, scale = quantize_per_channel(w)
    assert torch.isfinite(scale).all() and q[0].abs().sum() == 0


@pytest.mark.parametrize("mode", ["w8a16", "w8a8"])
def test_int8_linear_close_to_fp32(mode):
    torch.manual_seed(0)
    lin = nn.Linear(256, 512, bias=True)
    q = Int8Linear.from_linear(lin, mode)
    q.fused_kernel = False
    x = torch.randn(3, 5, 256)
    ref = lin(x)
    if mode == "w8a8":
        if not torch.cuda.is_available():
            pytest.skip("int8 matmul needs a gpu")
        q, x, ref = q.cuda(), x.cuda(), ref.cuda()
    out = q(x)
    assert out.shape == ref.shape
    assert (out - ref).abs().max() / ref.abs().max() < 0.03


@GPU
@pytest.mark.skipif(int8.w8a16_matmul is None, reason="triton not installed")
@pytest.mark.parametrize("rows", [1, 7, 16, 33, 300])
def test_triton_kernel_matches_reference(rows):
    torch.manual_seed(rows)
    lin = nn.Linear(896, 1152, bias=True).cuda().half()
    q = Int8Linear.from_linear(lin, "w8a16").cuda()
    x = torch.randn(rows, 896, device="cuda", dtype=torch.float16)
    ref = x.float() @ q.dequantized().float().t() + lin.bias.float()
    out = q(x).float()
    assert (out - ref).abs().max() / ref.abs().max() < 2e-3


@GPU
def test_quantized_model_memory_and_greedy_agreement(tok):
    model = load_qwen2(CKPT, "cuda", torch.float16)
    before = weight_bytes(model)
    prompts = [tok.encode_chat(p) for p in PROMPTS]
    params = SamplingParams(temperature=0.0, max_tokens=24)
    ref = Engine(model, tok.eos_ids, max_batch=4, max_len=256, kv_cache_gb=0.1).generate(prompts, params)

    quantize_model(model, "w8a16")
    assert weight_bytes(model) < 0.55 * before
    ids = torch.tensor([[1, 50, 151000]], device="cuda")
    ref_embed = load_qwen2(CKPT, "cuda", torch.float16).embed(ids)
    assert (model.embed(ids) - ref_embed).abs().max() < 0.01
    out = Engine(model, tok.eos_ids, max_batch=4, max_len=256, kv_cache_gb=0.1).generate(prompts, params)

    prefix = [next((i for i, (a, b) in enumerate(zip(r, o)) if a != b), min(len(r), len(o))) for r, o in zip(ref, out)]
    assert sum(prefix) / sum(len(r) for r in ref) > 0.5
    assert all(p >= 4 for p in prefix)
