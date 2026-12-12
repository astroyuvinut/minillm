import argparse
import time

import torch

from minillm.engine.kv_cache import KVCache
from minillm.engine.sampler import SamplingParams, make_generator, sample
from minillm.model.loader import load_qwen2
from minillm.tokenizer import Tokenizer

DEFAULT_CKPT = "checkpoints/qwen2.5-0.5b-instruct"


def model_device(model):
    return model.device


@torch.inference_mode()
def generate_naive(model, prompt_ids, params: SamplingParams, eos_ids=(), on_token=None):
    device = model_device(model)
    tokens = torch.tensor([prompt_ids], device=device)
    gen = make_generator(params, device)
    out = []
    for _ in range(params.max_tokens):
        logits = model(tokens, last_only=True)[:, -1]
        nxt = sample(logits, params, gen)
        tok = nxt.item()
        out.append(tok)
        if on_token:
            on_token(tok)
        if tok in eos_ids and not params.ignore_eos:
            break
        tokens = torch.cat([tokens, nxt[:, None]], dim=1)
    return out


@torch.inference_mode()
def generate_cached(model, prompt_ids, params: SamplingParams, eos_ids=(), on_token=None, cache=None):
    device = model_device(model)
    if cache is None:
        cache = KVCache(model.cfg, 1, len(prompt_ids) + params.max_tokens, device, model.dtype)
    gen = make_generator(params, device)
    logits = model(torch.tensor([prompt_ids], device=device), cache=cache, last_only=True)[:, -1]
    out = []
    for i in range(params.max_tokens):
        nxt = sample(logits, params, gen)
        tok = nxt.item()
        out.append(tok)
        if on_token:
            on_token(tok)
        if (tok in eos_ids and not params.ignore_eos) or i == params.max_tokens - 1:
            break
        logits = model(nxt[:, None], cache=cache)[:, -1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt")
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--top-k", type=int, default=0)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--naive", action="store_true")
    ap.add_argument("--int8", choices=["w8a16", "w8a8"], default=None)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    dtype = torch.float16 if args.device == "cuda" else torch.float32
    model = load_qwen2(args.ckpt, device=args.device, dtype=dtype)
    if args.int8:
        from minillm.quant.int8 import quantize_model

        quantize_model(model, args.int8)
    tok = Tokenizer(args.ckpt)
    params = SamplingParams(args.temperature, args.top_k, args.top_p, args.max_tokens, args.seed)

    ids = tok.encode_chat(args.prompt)
    produced = []
    printed = ""

    def stream(t):
        nonlocal printed
        produced.append(t)
        text = tok.decode(produced)
        print(text[len(printed):], end="", flush=True)
        printed = text

    if args.naive:
        run = lambda: generate_naive(model, ids, params, tok.eos_ids, on_token=stream)
    elif args.device == "cuda":
        from minillm.engine.engine import Engine

        engine = Engine(model, tok.eos_ids, max_batch=1, max_len=len(ids) + params.max_tokens + 16, kv_cache_gb=0.25)

        def run():
            seq = engine.add(ids, params, on_token=stream)
            engine.run()
            return seq.output
    else:
        run = lambda: generate_cached(model, ids, params, tok.eos_ids, on_token=stream)

    start = time.perf_counter()
    out = run()
    elapsed = time.perf_counter() - start
    print(f"\n\n[{len(out)} tokens in {elapsed:.2f}s, {len(out) / elapsed:.1f} tok/s, prompt {len(ids)} tokens]")


if __name__ == "__main__":
    main()
