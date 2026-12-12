import torch
import triton
import triton.language as tl


def _configs():
    grid = [(16, bn, bk, 4) for bn in (32, 64, 128) for bk in (128, 256)]
    grid += [(bm, bn, bk, 4) for bm in (32, 64) for bn in (64, 128) for bk in (64, 128)]
    grid += [(128, bn, 64, 8) for bn in (64, 128)]
    return [triton.Config({"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk}, num_warps=w, num_stages=st)
            for bm, bn, bk, w in grid for st in (3, 4)]


def _prune(configs, named_args, **kwargs):
    m_key = named_args["M_KEY"]
    keep = [c for c in configs if c.kwargs["BLOCK_M"] <= max(16, m_key)]
    if m_key <= 16:
        keep = [c for c in keep if c.kwargs["BLOCK_M"] == 16]
    return keep


@triton.autotune(configs=_configs(), key=["M_KEY", "N", "K"], prune_configs_by={"early_config_prune": _prune},
                 cache_results=True)
@triton.jit
def _w8a16_kernel(x_ptr, w_ptr, s_ptr, b_ptr, out_ptr, M, N, K, M_KEY,
                  stride_xm, stride_xk, stride_wn, stride_wk, stride_om, stride_on,
                  HAS_BIAS: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)

    x_ptrs = x_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk
    w_ptrs = w_ptr + rn[:, None] * stride_wn + rk[None, :] * stride_wk
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for k in range(0, tl.cdiv(K, BLOCK_K)):
        k_ok = rk[None, :] < K - k * BLOCK_K
        x = tl.load(x_ptrs, mask=(rm[:, None] < M) & k_ok, other=0.0)
        w = tl.load(w_ptrs, mask=(rn[:, None] < N) & k_ok, other=0)
        acc = tl.dot(x, tl.trans(w.to(x.dtype)), acc)
        x_ptrs += BLOCK_K * stride_xk
        w_ptrs += BLOCK_K * stride_wk

    scale = tl.load(s_ptr + rn, mask=rn < N, other=0.0)
    acc = acc * scale[None, :]
    if HAS_BIAS:
        acc += tl.load(b_ptr + rn, mask=rn < N, other=0.0).to(tl.float32)[None, :]

    out_ptrs = out_ptr + rm[:, None] * stride_om + rn[None, :] * stride_on
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


def m_bucket(m):
    return 16 if m <= 16 else 1 << (m - 1).bit_length()


def w8a16_matmul(x, qweight, scale, bias=None):
    m, k = x.shape
    n = qweight.shape[0]
    out = torch.empty(m, n, device=x.device, dtype=x.dtype)

    def grid(meta):
        return triton.cdiv(m, meta["BLOCK_M"]), triton.cdiv(n, meta["BLOCK_N"])

    _w8a16_kernel[grid](
        x, qweight, scale, bias if bias is not None else scale, out, m, n, k, m_bucket(m),
        x.stride(0), x.stride(1), qweight.stride(0), qweight.stride(1), out.stride(0), out.stride(1),
        HAS_BIAS=bias is not None,
    )
    return out
