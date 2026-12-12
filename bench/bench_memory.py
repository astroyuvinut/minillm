import argparse
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench_batching import STYLES, TOPICS
from common import save, sync
from minillm.engine.engine import Engine
from minillm.engine.sampler import SamplingParams
from minillm.model.loader import load_qwen2
from minillm.tokenizer import Tokenizer

CKPT = Path(__file__).resolve().parents[1] / "checkpoints" / "qwen2.5-0.5b-instruct"


def workload(tok, n, seed):
    rng = random.Random(seed)
    return [tok.encode_chat(rng.choice(STYLES).format(rng.choice(TOPICS))) for _ in range(n)]


def run(model, tok, prompts, args, reserve_full):
    engine = Engine(model, tok.eos_ids, max_batch=args.max_batch, max_len=args.max_len,
                    kv_cache_gb=args.kv_gb, reserve_full=reserve_full, prefix_caching=False)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens)
    seqs = [engine.add(p, params) for p in prompts]

    running, waste = [], []
    sync()
    start = time.perf_counter()
    while engine.has_work():
        engine.step()
        live = engine.scheduler.running
        if live:
            allocated = sum(len(engine.blocks.table(s)) for s in live) * engine.blocks.block_size
            used = sum(s.length for s in live)
            running.append(len(live))
            waste.append(1 - used / allocated)
    sync()
    secs = time.perf_counter() - start

    produced = sum(len(s.output) for s in seqs)
    stats = engine.stats()
    del engine
    torch.cuda.empty_cache()
    return {
        "tok_per_s": produced / secs,
        "seconds": secs,
        "output_tokens": produced,
        "peak_running": max(running),
        "mean_running": sum(running) / len(running),
        "mean_kv_waste": sum(waste) / len(waste),
        "preemptions": stats["preemptions"],
        "kv_blocks": stats["kv_blocks"],
        "kv_cache_mb": stats["kv_cache_mb"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=128)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--max-len", type=int, default=640)
    ap.add_argument("--max-batch", type=int, default=64)
    ap.add_argument("--kv-gb", type=float, default=0.125)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    model = load_qwen2(CKPT, device="cuda", dtype=torch.float16)
    tok = Tokenizer(CKPT)
    prompts = workload(tok, args.requests, args.seed)

    results = {}
    for name, reserve in [("contiguous", True), ("paged", False)]:
        results[name] = run(model, tok, prompts, args, reserve)
        r = results[name]
        print(f"{name:>10}: {r['tok_per_s']:7.1f} tok/s  peak running {r['peak_running']:3d}  "
              f"mean running {r['mean_running']:5.1f}  kv waste {100 * r['mean_kv_waste']:4.1f}%  "
              f"preemptions {r['preemptions']}")

    save("memory", {"args": vars(args), "results": results})


if __name__ == "__main__":
    main()
