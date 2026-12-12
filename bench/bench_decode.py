import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import save, sync, timed
from minillm.engine.engine import Engine
from minillm.engine.kv_cache import KVCache
from minillm.engine.sampler import SamplingParams
from minillm.generate import generate_cached, generate_naive
from minillm.model.loader import load_qwen2
from minillm.tokenizer import Tokenizer

CKPT = Path(__file__).resolve().parents[1] / "checkpoints" / "qwen2.5-0.5b-instruct"
PROMPT = "Write a detailed explanation of how a CPU cache hierarchy works, with examples."


@torch.inference_mode()
def step_latency(model, lengths, device, dtype, rounds):
    rows = []
    vocab = model.cfg.vocab_size
    spin = torch.randint(0, vocab, (1, 512), device=device)
    for _ in range(30):
        model(spin, last_only=True)
    sync()
    for n in lengths:
        ids = torch.randint(0, vocab, (1, n), device=device)
        cache = KVCache(model.cfg, 1, n + 1, device, dtype)
        model(ids, cache=cache)

        def one_step():
            cache.length = n
            model(ids[:, -1:], cache=cache)

        methods = {"naive_ms": (lambda: model(ids, last_only=True), 8), "cached_ms": (one_step, 30)}
        engine = None
        if device == "cuda":
            engine = Engine(model, max_batch=1, max_len=n + 16, cuda_graphs=True, kv_cache_gb=0.25)
            seq = engine.add(ids[0].tolist(), SamplingParams(max_tokens=8, ignore_eos=True))
            engine.step()
            engine.blocks.append(seq)
            methods["cuda_graph_ms"] = (lambda: engine.runner.decode([seq]), 50)

        samples = {k: [] for k in methods}
        for _ in range(rounds):
            for name, (fn, iters) in methods.items():
                samples[name].append(timed(fn, warmup=3, iters=iters) * 1e3)
        row = {"context": n} | {k: statistics.median(v) for k, v in samples.items()}
        row["spread_pct"] = max(100 * (max(v) - min(v)) / statistics.median(v) for v in samples.values())
        rows.append(row)
        print("  ".join(f"{k} {v:8.2f}" for k, v in row.items()))
        del engine
        if device == "cuda":
            torch.cuda.empty_cache()
    return rows


def end_to_end(model, tok, device, max_tokens):
    ids = tok.encode_chat(PROMPT)
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens)
    out = {}
    for name, fn in [("naive", generate_naive), ("cached", generate_cached)]:
        fn(model, ids, SamplingParams(max_tokens=8))
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        sync()
        start = time.perf_counter()
        toks = fn(model, ids, params)
        sync()
        secs = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else None
        out[name] = {"tokens": len(toks), "seconds": secs, "tok_per_s": len(toks) / secs, "peak_mem_mb": peak}
        print(f"{name:>6}: {len(toks)} tokens, {len(toks) / secs:.1f} tok/s, peak {peak and round(peak)} MB")
    if device == "cuda":
        engine = Engine(model, tok.eos_ids, max_batch=1, max_len=len(ids) + max_tokens + 16, cuda_graphs=True,
                        kv_cache_gb=0.25)
        engine.generate([ids], SamplingParams(max_tokens=8))
        torch.cuda.reset_peak_memory_stats()
        sync()
        start = time.perf_counter()
        toks = engine.generate([ids], params)[0]
        sync()
        secs = time.perf_counter() - start
        peak = torch.cuda.max_memory_allocated() / 2**20
        out["cuda_graph"] = {"tokens": len(toks), "seconds": secs, "tok_per_s": len(toks) / secs, "peak_mem_mb": peak}
        print(f"cuda graph: {len(toks)} tokens, {len(toks) / secs:.1f} tok/s, peak {round(peak)} MB")

    out["prompt_tokens"] = len(ids)
    return out


def plot(rows, path):
    import matplotlib.pyplot as plt

    ctx = [r["context"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(ctx, [r["naive_ms"] for r in rows], "o-", label="naive (recompute everything)")
    ax.plot(ctx, [r["cached_ms"] for r in rows], "o-", label="kv cache")
    if "cuda_graph_ms" in rows[0]:
        ax.plot(ctx, [r["cuda_graph_ms"] for r in rows], "o-", label="kv cache + cuda graph")
    ax.set_yscale("log")
    ax.set_xscale("log", base=2)
    ax.set_xlabel("context length (tokens)")
    ax.set_ylabel("time per generated token (ms)")
    ax.set_title("decode step latency, Qwen2.5-0.5B fp16")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="64,128,256,512,1024,2048,4096")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = load_qwen2(CKPT, device=device, dtype=dtype)
    tok = Tokenizer(CKPT)

    rows = step_latency(model, [int(x) for x in args.lengths.split(",")], device, dtype, args.rounds)
    e2e = end_to_end(model, tok, device, args.max_tokens)

    out = save("decode", {"dtype": str(dtype), "step_latency": rows, "end_to_end": e2e})
    plot(rows, out.with_suffix(".png"))


if __name__ == "__main__":
    main()
