import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import save
from minillm.engine.engine import Engine
from minillm.engine.sampler import SamplingParams
from minillm.model.loader import load_qwen2
from minillm.quant.int8 import quantize_model

CKPT = Path(__file__).resolve().parents[1] / "checkpoints" / "qwen2.5-0.5b-instruct"


def graph_ms(fn, reps=20, rounds=5):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn()
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(reps):
            fn()
    best = float("inf")
    for _ in range(rounds):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        torch.cuda.synchronize()
        best = min(best, a.elapsed_time(b) / reps)
    return best


def module_bytes(mods):
    seen, total = set(), 0
    for m in mods:
        for t in list(m.parameters()) + list(m.buffers()):
            if t is not None and t.data_ptr() not in seen:
                seen.add(t.data_ptr())
                total += t.numel() * t.element_size()
    return total


@torch.inference_mode()
def breakdown(model, rows, context, step_samples=200):
    engine = Engine(model, [], max_batch=rows, max_len=context + 64, kv_cache_gb=1.0, prefix_caching=False)
    seqs = [engine.add(list(range(1000 + i, 1000 + i + context)), SamplingParams(max_tokens=64, ignore_eos=True))
            for i in range(rows)]
    while any(not s.output for s in seqs):
        engine.step()
    for s in seqs:
        engine.blocks.append(s)

    runner = engine.runner
    n_blk = runner._bucket(runner.context_sizes, max(engine.blocks.blocks_for(s.length) for s in seqs))
    graph_rows = runner._bucket(runner.batch_sizes, rows)
    packed = runner._pack(seqs, graph_rows, n_blk).to("cuda")
    tokens, positions, slots, tables = packed[:, 0:1], packed[:, 1:2], packed[:, 2], packed[:, 3:]
    if runner.fused_attention:
        mask = None
        view = runner.cache.decode_view(slots, tables, positions[:, 0] + 1)
    else:
        mask = (torch.arange(n_blk * runner.bs, device="cuda")[None, :] <= positions)[:, None, None, :]
        view = runner.cache.view(slots, tables)
    x = model.embed(tokens)
    cos, sin = model.rotary(positions, x.dtype)
    blocks = model.blocks
    attn = blocks[0].attn
    q = torch.randn(graph_rows, attn.n_kv_heads, 1, attn.head_dim, device="cuda", dtype=x.dtype)

    def full():
        runner._decode_forward(packed, n_blk)

    def attention_layers():
        for blk in blocks:
            blk.attn(blk.attn_norm(x), cos, sin, view, mask)

    def kv_write_gather():
        for i in range(len(blocks)):
            view.write(i, q, q) if runner.fused_attention else view.update(i, q, q)

    def projections():
        for blk in blocks:
            h = blk.attn.qkv(blk.attn_norm(x))
            blk.attn.o(h[..., :blk.attn.q_size])

    def mlp_layers():
        for blk in blocks:
            blk.mlp(blk.mlp_norm(x))

    def head():
        model.lm_head(model.norm(x))

    kv_name = "  kv cache write" if runner.fused_attention else "  kv write + gather"
    parts = {name: graph_ms(fn) for name, fn in [
        ("decode step", full), ("attention blocks", attention_layers), ("  qkv + o projections", projections),
        (kv_name, kv_write_gather), ("mlp blocks", mlp_layers), ("final norm + lm_head", head)]}

    kv_bytes = sum(s.length for s in seqs) * model.cfg.kv_bytes_per_token(2)
    weight = {
        "decode step": module_bytes([model]),
        "attention blocks": module_bytes([b.attn for b in blocks]),
        "  qkv + o projections": module_bytes([b.attn for b in blocks]),
        "mlp blocks": module_bytes([b.mlp for b in blocks]),
        "final norm + lm_head": module_bytes([model.norm, model.lm_head]),
        kv_name: 0,
    }
    traffic = {k: weight[k] + (kv_bytes if k in ("decode step", "attention blocks") else 0) for k in parts}
    traffic[kv_name] = (rows * model.cfg.kv_bytes_per_token(2)) if runner.fused_attention else 2 * kv_bytes

    host = []
    for _ in range(step_samples):
        torch.cuda.synchronize()
        t = time.perf_counter()
        engine.step()
        torch.cuda.synchronize()
        host.append((time.perf_counter() - t) * 1e3)
        if engine.scheduler.num_active < rows:
            break
    host.sort()
    parts["engine.step wall (p50)"] = host[len(host) // 2]
    rows_out = {k: {"ms": v, "gb_s": traffic[k] / (v * 1e-3) / 1e9 if k in traffic and v else None}
                for k, v in parts.items()}
    del engine
    torch.cuda.empty_cache()
    return rows_out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="1x512,1x4096,32x512")
    args = ap.parse_args()
    out = {}
    for name, mode in [("fp16", None), ("int8_w8a16", "w8a16")]:
        model = load_qwen2(CKPT, "cuda", torch.float16)
        if mode:
            quantize_model(model, mode)
        for cfg in args.configs.split(","):
            rows, ctx = map(int, cfg.split("x"))
            res = breakdown(model, rows, ctx)
            out[f"{name} b={rows} ctx={ctx}"] = res
            print(f"\n{name}  batch {rows}  context {ctx}")
            for k, v in res.items():
                bw = f"{v['gb_s']:6.0f} GB/s" if v["gb_s"] else ""
                print(f"  {k:<26} {v['ms']:7.3f} ms  {bw}")
        del model
        torch.cuda.empty_cache()
    save("decode_profile", out)


if __name__ == "__main__":
    main()
