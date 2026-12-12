import pytest
import torch

from conftest import HAS_GPU

if not HAS_GPU:
    pytest.skip("needs a gpu", allow_module_level=True)
pytest.importorskip("triton")

from minillm.kernels.paged_attention import paged_decode_attention, reference_decode_attention


def make_case(batch, lengths, dtype, block_size=16, kv_heads=2, q_heads=14, dim=64, num_blocks=600, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    k = torch.randn(num_blocks * block_size, kv_heads, dim, device="cuda", dtype=dtype, generator=g)
    v = torch.randn(num_blocks * block_size, kv_heads, dim, device="cuda", dtype=dtype, generator=g)
    q = torch.randn(batch, q_heads, dim, device="cuda", dtype=dtype, generator=g)
    width = max(-(-n // block_size) for n in lengths) + 2
    perm = torch.randperm(num_blocks - 1, device="cuda", generator=g) + 1
    tables = torch.zeros(batch, width, dtype=torch.long, device="cuda")
    used = 0
    for b, n in enumerate(lengths):
        need = -(-n // block_size)
        tables[b, :need] = perm[used:used + need]
        used += need
    lens = torch.tensor(lengths, dtype=torch.long, device="cuda")
    return q, k, v, tables, lens


@pytest.mark.parametrize("lengths", [[1], [17], [64], [513], [4000], [1, 31, 300, 2049, 16, 777]])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_matches_reference(lengths, dtype):
    q, k, v, tables, lens = make_case(len(lengths), lengths, dtype)
    out = paged_decode_attention(q, k, v, tables, lens, 16)
    ref = reference_decode_attention(q, k, v, tables, lens, 16)
    tol = 2e-3 if dtype == torch.float16 else 1e-5
    assert (out.float() - ref.float()).abs().max() < tol


def test_padded_rows_do_not_produce_nans():
    q, k, v, tables, lens = make_case(4, [40, 1, 1, 1], torch.float16)
    tables[1:] = 0
    out = paged_decode_attention(q, k, v, tables, lens, 16)
    assert torch.isfinite(out).all()


def test_runs_inside_cuda_graph():
    q, k, v, tables, lens = make_case(3, [100, 200, 300], torch.float16)
    paged_decode_attention(q, k, v, tables, lens, 16)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = paged_decode_attention(q, k, v, tables, lens, 16)
    lens.copy_(torch.tensor([50, 60, 70], device="cuda"))
    graph.replay()
    ref = reference_decode_attention(q, k, v, tables, lens, 16)
    assert (out.float() - ref.float()).abs().max() < 2e-3
