import math

import torch
import triton
import triton.language as tl


@triton.jit
def _split_kernel(q_ptr, k_ptr, v_ptr, table_ptr, len_ptr, acc_ptr, m_ptr, l_ptr,
                  stride_qb, stride_qh, stride_ks, stride_kh, stride_tb,
                  stride_ab, stride_ah, stride_as, stride_ag, stride_mb, stride_mh, stride_ms,
                  scale, split_len,
                  GROUP: tl.constexpr, G_PAD: tl.constexpr, D: tl.constexpr, BS: tl.constexpr,
                  BLOCK_N: tl.constexpr, IEEE: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    s = tl.program_id(2)
    length = tl.load(len_ptr + b)
    start = s * split_len
    end = tl.minimum(start + split_len, length)

    g = tl.arange(0, G_PAD)
    d = tl.arange(0, D)
    g_ok = g < GROUP
    q = tl.load(q_ptr + b * stride_qb + (h * GROUP + g)[:, None] * stride_qh + d[None, :],
                mask=g_ok[:, None], other=0.0)

    m_i = tl.full([G_PAD], float("-inf"), tl.float32)
    l_i = tl.zeros([G_PAD], tl.float32)
    acc = tl.zeros([G_PAD, D], tl.float32)

    for n0 in range(start, end, BLOCK_N):
        pos = n0 + tl.arange(0, BLOCK_N)
        valid = pos < end
        block = tl.load(table_ptr + b * stride_tb + pos // BS, mask=valid, other=0)
        slot = block.to(tl.int64) * BS + pos % BS
        offs = slot[:, None] * stride_ks + h * stride_kh + d[None, :]
        k = tl.load(k_ptr + offs, mask=valid[:, None], other=0.0)
        if IEEE:
            scores = tl.dot(q, tl.trans(k), input_precision="ieee")
        else:
            scores = tl.dot(q, tl.trans(k))
        scores = tl.where(valid[None, :], scores * scale, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, 1))
        p = tl.exp(scores - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(v_ptr + offs, mask=valid[:, None], other=0.0)
        if IEEE:
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new

    base = b * stride_mb + h * stride_mh + s * stride_ms + g
    tl.store(m_ptr + base, m_i)
    tl.store(l_ptr + base, l_i)
    tl.store(acc_ptr + b * stride_ab + h * stride_ah + s * stride_as + g[:, None] * stride_ag + d[None, :], acc)


@triton.jit
def _reduce_kernel(acc_ptr, m_ptr, l_ptr, out_ptr,
                   stride_ab, stride_ah, stride_as, stride_ag, stride_mb, stride_mh, stride_ms,
                   stride_ob, stride_oh,
                   SPLITS: tl.constexpr, GROUP: tl.constexpr, G_PAD: tl.constexpr, D: tl.constexpr):
    b = tl.program_id(0)
    h = tl.program_id(1)
    g = tl.arange(0, G_PAD)
    d = tl.arange(0, D)

    m_run = tl.full([G_PAD], float("-inf"), tl.float32)
    l_run = tl.zeros([G_PAD], tl.float32)
    acc = tl.zeros([G_PAD, D], tl.float32)
    for s in range(SPLITS):
        base = b * stride_mb + h * stride_mh + s * stride_ms + g
        m_s = tl.load(m_ptr + base)
        l_s = tl.load(l_ptr + base)
        a_s = tl.load(acc_ptr + b * stride_ab + h * stride_ah + s * stride_as + g[:, None] * stride_ag + d[None, :])
        m_new = tl.maximum(m_run, m_s)
        safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        c_run = tl.exp(m_run - safe)
        c_s = tl.exp(m_s - safe)
        acc = acc * c_run[:, None] + a_s * c_s[:, None]
        l_run = l_run * c_run + l_s * c_s
        m_run = m_new

    out = acc / l_run[:, None]
    g_ok = g < GROUP
    tl.store(out_ptr + b * stride_ob + (h * GROUP + g)[:, None] * stride_oh + d[None, :],
             out.to(out_ptr.dtype.element_ty), mask=g_ok[:, None])


_SM_COUNT = {}


def num_splits(batch, kv_heads, max_tokens, block_n, device):
    if device not in _SM_COUNT:
        _SM_COUNT[device] = torch.cuda.get_device_properties(device).multi_processor_count
    target = 4 * _SM_COUNT[device]
    tiles = max(1, math.ceil(max_tokens / block_n))
    return max(1, min(tiles, math.ceil(target / (batch * kv_heads))))


def paged_decode_attention(q, k_cache, v_cache, block_tables, context_lens, block_size, scale=None, block_n=64):
    batch, q_heads, dim = q.shape
    kv_heads = k_cache.shape[1]
    group = q_heads // kv_heads
    g_pad = max(16, triton.next_power_of_2(group))
    max_tokens = block_tables.shape[1] * block_size
    splits = num_splits(batch, kv_heads, max_tokens, block_n, q.device)
    split_len = math.ceil(math.ceil(max_tokens / splits) / block_n) * block_n
    splits = math.ceil(max_tokens / split_len)
    scale = scale if scale is not None else dim ** -0.5

    acc = torch.empty(batch, kv_heads, splits, g_pad, dim, device=q.device, dtype=torch.float32)
    m = torch.empty(batch, kv_heads, splits, g_pad, device=q.device, dtype=torch.float32)
    l = torch.empty_like(m)
    out = torch.empty_like(q)
    q = q.contiguous()
    ieee = q.dtype == torch.float32

    _split_kernel[(batch, kv_heads, splits)](
        q, k_cache, v_cache, block_tables, context_lens, acc, m, l,
        q.stride(0), q.stride(1), k_cache.stride(0), k_cache.stride(1), block_tables.stride(0),
        acc.stride(0), acc.stride(1), acc.stride(2), acc.stride(3), m.stride(0), m.stride(1), m.stride(2),
        scale, split_len,
        GROUP=group, G_PAD=g_pad, D=dim, BS=block_size, BLOCK_N=block_n, IEEE=ieee, num_warps=4, num_stages=2,
    )
    _reduce_kernel[(batch, kv_heads)](
        acc, m, l, out,
        acc.stride(0), acc.stride(1), acc.stride(2), acc.stride(3), m.stride(0), m.stride(1), m.stride(2),
        out.stride(0), out.stride(1),
        SPLITS=splits, GROUP=group, G_PAD=g_pad, D=dim, num_warps=4,
    )
    return out


def reference_decode_attention(q, k_cache, v_cache, block_tables, context_lens, block_size, scale=None):
    batch, q_heads, dim = q.shape
    kv_heads = k_cache.shape[1]
    scale = scale if scale is not None else dim ** -0.5
    out = torch.empty_like(q)
    for b in range(batch):
        n = int(context_lens[b])
        pos = torch.arange(n, device=q.device)
        slots = block_tables[b, pos // block_size].long() * block_size + pos % block_size
        k = k_cache[slots].float().repeat_interleave(q_heads // kv_heads, dim=1)
        v = v_cache[slots].float().repeat_interleave(q_heads // kv_heads, dim=1)
        scores = torch.einsum("hd,nhd->hn", q[b].float(), k) * scale
        out[b] = torch.einsum("hn,nhd->hd", scores.softmax(-1), v).to(q.dtype)
    return out
