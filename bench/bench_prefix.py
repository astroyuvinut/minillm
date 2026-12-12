import argparse
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench_batching import TOPICS
from common import save, sync
from minillm.engine.engine import Engine
from minillm.engine.sampler import SamplingParams
from minillm.model.loader import load_qwen2
from minillm.tokenizer import Tokenizer

CKPT = Path(__file__).resolve().parents[1] / "checkpoints" / "qwen2.5-0.5b-instruct"

SYSTEM = (
    "You are the support assistant for a cloud storage company. Follow the policy below exactly.\n"
    + "\n".join(f"Policy {i}: answers must be accurate, short, polite, and must not promise refunds, "
                f"discounts or timelines that are not listed in section {i}." for i in range(1, 21))
)


def run(model, tok, prompts, args, prefix_caching):
    engine = Engine(model, tok.eos_ids, max_batch=args.max_batch, max_len=args.max_len,
                    kv_cache_gb=0.5, prefix_caching=prefix_caching)
    params = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True)
    engine.generate(prompts[:2], SamplingParams(max_tokens=2))

    sync()
    start = time.perf_counter()
    seqs = [engine.add(p, params) for p in prompts]
    engine.run()
    sync()
    secs = time.perf_counter() - start
    ttft = [s.ttft * 1e3 for s in seqs]
    stats = engine.stats()
    del engine
    torch.cuda.empty_cache()
    return {
        "seconds": secs,
        "tok_per_s": sum(len(s.output) for s in seqs) / secs,
        "ttft_ms_mean": statistics.mean(ttft),
        "ttft_ms_p50": statistics.median(ttft),
        "ttft_ms_p99": sorted(ttft)[int(0.99 * (len(ttft) - 1))],
        "prefix_hit_rate": stats["prefix_hit_rate"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--max-batch", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=1024)
    args = ap.parse_args()

    model = load_qwen2(CKPT, device="cuda", dtype=torch.float16)
    tok = Tokenizer(CKPT)
    prompts = [tok.encode_chat([{"role": "system", "content": SYSTEM},
                                {"role": "user", "content": f"Question {i}: tell me about {TOPICS[i % len(TOPICS)]}."}])
               for i in range(args.requests)]
    print(f"prompt length ~{len(prompts[0])} tokens, shared system prompt")

    results = {}
    for name, on in [("off", False), ("on", True)]:
        results[name] = r = run(model, tok, prompts, args, on)
        print(f"prefix cache {name:>3}: {r['seconds']:.2f}s  ttft mean {r['ttft_ms_mean']:.0f} ms  "
              f"p50 {r['ttft_ms_p50']:.0f}  p99 {r['ttft_ms_p99']:.0f}  hit rate {100 * r['prefix_hit_rate']:.0f}%")

    save("prefix", {"args": vars(args), "prompt_tokens": len(prompts[0]), "results": results})


if __name__ == "__main__":
    main()
