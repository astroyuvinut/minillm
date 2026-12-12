import argparse
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench_batching import STYLES, TOPICS
from common import save, sync
from minillm.engine.engine import Engine
from minillm.engine.sampler import SamplingParams
from minillm.model.loader import load_qwen2
from minillm.quant.int8 import quantize_model
from minillm.tokenizer import Tokenizer

CKPT = Path(__file__).resolve().parents[1] / "checkpoints" / "qwen2.5-0.5b-instruct"
PROMPT = "Write a detailed explanation of how a CPU cache hierarchy works, with examples."


def hf_single(model, ids, n, **gen):
    x = torch.tensor([ids], device="cuda")
    kwargs = dict(max_new_tokens=n, min_new_tokens=n, do_sample=False, pad_token_id=0, **gen)
    for _ in range(2):
        model.generate(x, **kwargs)
    sync()
    start = time.perf_counter()
    out = model.generate(x, **kwargs)
    sync()
    return (out.shape[1] - len(ids)) / (time.perf_counter() - start)


def hf_batched(model, tok, reqs, batch):
    useful = 0
    sync()
    start = time.perf_counter()
    for i in range(0, len(reqs), batch):
        chunk = reqs[i:i + batch]
        width = max(len(p) for p, _ in chunk)
        ids = torch.tensor([[0] * (width - len(p)) + p for p, _ in chunk], device="cuda")
        mask = torch.tensor([[0] * (width - len(p)) + [1] * len(p) for p, _ in chunk], device="cuda")
        longest = max(n for _, n in chunk)
        model.generate(ids, attention_mask=mask, max_new_tokens=longest, min_new_tokens=longest, do_sample=False,
                       pad_token_id=0)
        useful += sum(n for _, n in chunk)
    sync()
    return useful / (time.perf_counter() - start)


def ours_single(model, tok, ids, n):
    engine = Engine(model, tok.eos_ids, max_batch=1, max_len=len(ids) + n + 16, kv_cache_gb=0.25)
    params = SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=True)
    engine.generate([ids], SamplingParams(max_tokens=8))
    sync()
    start = time.perf_counter()
    engine.generate([ids], params)
    sync()
    return n / (time.perf_counter() - start)


def ours_batched(model, tok, reqs, batch, max_len):
    engine = Engine(model, tok.eos_ids, max_batch=batch, max_len=max_len, kv_cache_gb=1.0)
    engine.generate([p for p, _ in reqs[:4]], SamplingParams(max_tokens=4))
    seqs = [engine.add(p, SamplingParams(max_tokens=n, ignore_eos=True)) for p, n in reqs]
    sync()
    start = time.perf_counter()
    engine.run()
    sync()
    return sum(len(s.output) for s in seqs) / (time.perf_counter() - start)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--requests", type=int, default=128)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip-compile", action="store_true")
    args = ap.parse_args()

    tok = Tokenizer(CKPT)
    ids = tok.encode_chat(PROMPT)
    rng = random.Random(args.seed)
    reqs = [(tok.encode_chat(rng.choice(STYLES).format(rng.choice(TOPICS))), rng.randint(32, 256))
            for _ in range(args.requests)]
    max_len = max(len(p) for p, _ in reqs) + 256 + 16
    results = {}

    hf = AutoModelForCausalLM.from_pretrained(CKPT, dtype=torch.float16, attn_implementation="sdpa").cuda().eval()
    results["hf_eager"] = {"single_tok_s": hf_single(hf, ids, args.tokens),
                           "batched_tok_s": hf_batched(hf, tok, reqs, args.batch)}
    print("hf eager:", results["hf_eager"])
    if not args.skip_compile:
        try:
            results["hf_static_compiled"] = {
                "single_tok_s": hf_single(hf, ids, args.tokens, cache_implementation="static")}
        except Exception as exc:
            results["hf_static_compiled"] = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
        print("hf static cache + compile:", results["hf_static_compiled"])
    del hf
    torch.cuda.empty_cache()

    for name, mode in [("minillm_fp16", None), ("minillm_int8", "w8a16")]:
        model = load_qwen2(CKPT, "cuda", torch.float16)
        if mode:
            quantize_model(model, mode)
        results[name] = {"single_tok_s": ours_single(model, tok, ids, args.tokens),
                         "batched_tok_s": ours_batched(model, tok, reqs, args.batch, max_len)}
        print(f"{name}:", results[name])
        del model
        torch.cuda.empty_cache()

    save("hf_comparison", {"args": vars(args), "results": results})


if __name__ == "__main__":
    main()
