import argparse
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import save, sync
from minillm.engine.engine import Engine
from minillm.engine.sampler import SamplingParams
from minillm.engine.static_batch import generate_static
from minillm.model.loader import load_qwen2
from minillm.tokenizer import Tokenizer

CKPT = Path(__file__).resolve().parents[1] / "checkpoints" / "qwen2.5-0.5b-instruct"

TOPICS = [
    "how a hash map handles collisions", "the causes of the french revolution", "how vaccines train the immune system",
    "why the sky is blue", "the rules of cricket", "how a transistor works", "what inflation is",
    "how to make a good cup of coffee", "the plot of a heist movie you invent", "how gradient descent works",
    "the history of the internet", "how airplanes stay in the air", "the water cycle", "how compilers work",
    "what a black hole is", "how to prepare for a coding interview",
]
STYLES = ["Explain {}.", "Write a short story about {}.", "Give me five bullet points on {}.",
          "Explain {} to a ten year old, then to an expert."]


def workload(tok, n, seed, min_out, max_out):
    rng = random.Random(seed)
    reqs = []
    for i in range(n):
        text = rng.choice(STYLES).format(rng.choice(TOPICS))
        reqs.append((tok.encode_chat(text), rng.randint(min_out, max_out)))
    return reqs


def static_utilization(reqs, c):
    useful = sum(n for _, n in reqs)
    steps = sum(max(n for _, n in reqs[i:i + c]) for i in range(0, len(reqs), c))
    return useful / (steps * c)


def run_static(model, tok, reqs, c):
    useful = 0
    sync()
    start = time.perf_counter()
    for i in range(0, len(reqs), c):
        chunk = reqs[i:i + c]
        longest = max(n for _, n in chunk)
        generate_static(model, [p for p, _ in chunk], SamplingParams(max_tokens=longest, ignore_eos=True),
                        pad_id=tok.tok.pad_token_id or 0)
        useful += sum(n for _, n in chunk)
    sync()
    return useful / (time.perf_counter() - start)


def run_continuous(model, tok, reqs, c, max_len, cuda_graphs=True):
    engine = Engine(model, tok.eos_ids, max_batch=c, max_len=max_len, cuda_graphs=cuda_graphs, kv_cache_gb=1.5)
    seqs = [engine.add(p, SamplingParams(max_tokens=n, ignore_eos=True)) for p, n in reqs]
    sync()
    start = time.perf_counter()
    engine.run()
    sync()
    secs = time.perf_counter() - start
    produced = sum(len(s.output) for s in seqs)
    steps = engine.steps
    del engine
    torch.cuda.empty_cache()
    return produced / secs, steps, produced / (steps * c)


def plot(rows, path):
    import matplotlib.pyplot as plt

    c = [r["concurrency"] for r in rows]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(c, [r["static_tok_s"] for r in rows], "o-", label="static batching")
    if "continuous_eager_tok_s" in rows[0]:
        ax.plot(c, [r["continuous_eager_tok_s"] for r in rows], "o-", label="continuous batching")
    ax.plot(c, [r["continuous_tok_s"] for r in rows], "o-", label="continuous batching + cuda graph")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(c, [str(x) for x in c])
    ax.set_xlabel("max concurrent requests")
    ax.set_ylabel("useful output tokens / s")
    ax.set_title("throughput, Qwen2.5-0.5B fp16, mixed output lengths")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print(f"saved {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--concurrency", default="1,4,8,16,32,64")
    ap.add_argument("--min-out", type=int, default=32)
    ap.add_argument("--max-out", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-eager", action="store_true")
    ap.add_argument("--name", default="batching")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = load_qwen2(CKPT, device=device, dtype=dtype)
    tok = Tokenizer(CKPT)
    reqs = workload(tok, args.requests, args.seed, args.min_out, args.max_out)
    max_len = max(len(p) for p, _ in reqs) + args.max_out + 8

    run_continuous(model, tok, reqs[:4], 4, max_len)

    rows = []
    for c in [int(x) for x in args.concurrency.split(",")]:
        row = {"concurrency": c, "static_tok_s": run_static(model, tok, reqs, c),
               "static_utilization": static_utilization(reqs, c)}
        if not args.skip_eager:
            row["continuous_eager_tok_s"] = run_continuous(model, tok, reqs, c, max_len, cuda_graphs=False)[0]
        tps, steps, util = run_continuous(model, tok, reqs, c, max_len, cuda_graphs=device == "cuda")
        row |= {"continuous_tok_s": tps, "continuous_utilization": util, "engine_steps": steps}
        rows.append(row)
        print("  ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))

    out = save(args.name, {
        "dtype": str(dtype), "requests": args.requests, "output_len_range": [args.min_out, args.max_out],
        "prompt_tokens_mean": sum(len(p) for p, _ in reqs) / len(reqs), "rows": rows,
    })
    plot(rows, out.with_suffix(".png"))


if __name__ == "__main__":
    main()
