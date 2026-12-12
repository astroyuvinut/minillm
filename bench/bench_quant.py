import argparse
import importlib
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import device_info, save, sync
from minillm.engine.engine import Engine
from minillm.engine.sampler import SamplingParams
from minillm.model.loader import load_qwen2
from minillm.quant.int8 import quantize_model, weight_bytes
from minillm.tokenizer import Tokenizer

CKPT = Path(__file__).resolve().parents[1] / "checkpoints" / "qwen2.5-0.5b-instruct"

CORPUS_MODULES = [
    "argparse", "asyncio", "collections", "contextlib", "csv", "dataclasses", "datetime", "decimal",
    "difflib", "email", "enum", "fractions", "functools", "heapq", "http.client", "inspect", "itertools",
    "json", "logging", "pathlib", "pickle", "random", "re", "shutil", "socket", "sqlite3", "statistics",
    "string", "subprocess", "tarfile", "textwrap", "threading", "typing", "unittest", "urllib.request",
    "uuid", "warnings", "zipfile",
]

VARIANTS = [
    ("fp16", None, False),
    ("int8 w8a16, layers only", "w8a16", False),
    ("int8 w8a16", "w8a16", True),
    ("int8 w8a8", "w8a8", True),
]


def corpus():
    docs = []
    for name in CORPUS_MODULES:
        mod = importlib.import_module(name)
        texts = [mod.__doc__ or ""]
        for attr in sorted(dir(mod)):
            obj = getattr(mod, attr, None)
            if not attr.startswith("_") and callable(obj) and getattr(obj, "__module__", None) == name:
                texts.append(obj.__doc__ or "")
        docs.append("\n\n".join(t.strip() for t in texts if t and len(t) > 80))
    return "\n\n".join(docs)


@torch.inference_mode()
def quality(model, reference, ids, window):
    nll, kl, agree, n = 0.0, 0.0, 0, 0
    for start in range(0, ids.numel() - 1, window):
        x = ids[start:start + window + 1][None]
        inputs, targets = x[:, :-1], x[0, 1:]
        lp = F.log_softmax(model(inputs)[0].float(), -1)
        ref_lp = lp if reference is model else F.log_softmax(reference(inputs)[0].float(), -1)
        nll -= lp.gather(-1, targets[:, None]).sum().item()
        kl += F.kl_div(lp, ref_lp, log_target=True, reduction="sum").item()
        agree += (lp.argmax(-1) == ref_lp.argmax(-1)).sum().item()
        n += targets.numel()
        del lp, ref_lp
    return {"perplexity": math.exp(nll / n), "kl_vs_fp16": kl / n, "top1_agreement": agree / n, "tokens": n}


def speed(model, tok, batch, max_tokens):
    prompts = [tok.encode_chat(f"Write a short story about a lighthouse keeper, part {i}.") for i in range(batch)]
    engine = Engine(model, tok.eos_ids, max_batch=batch, max_len=512, kv_cache_gb=0.5)
    engine.generate(prompts[:1], SamplingParams(max_tokens=8))
    engine.generate(prompts, SamplingParams(max_tokens=8))
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    rates = []
    for _ in range(3):
        sync()
        start = time.perf_counter()
        engine.generate(prompts, params)
        sync()
        rates.append(batch * max_tokens / (time.perf_counter() - start))
    del engine
    torch.cuda.empty_cache()
    return sorted(rates)[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--max-eval-tokens", type=int, default=65536)
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()

    tok = Tokenizer(CKPT)
    ids = torch.tensor(tok.encode(corpus())[: args.max_eval_tokens + 1], device="cuda")
    print(f"eval corpus: {ids.numel() - 1} tokens of Python standard library docstrings")

    reference = load_qwen2(CKPT, "cuda", torch.float16)
    results = {}
    for name, mode, head in VARIANTS:
        if mode:
            model = quantize_model(load_qwen2(CKPT, "cuda", torch.float16), mode, lm_head=head)
        else:
            model = reference
        r = quality(model, reference, ids, args.window)
        r["weight_mb"] = weight_bytes(model) / 2**20
        r["decode_tok_s_b1"] = speed(model, tok, 1, args.max_tokens)
        r["decode_tok_s_b32"] = speed(model, tok, 32, args.max_tokens)
        results[name] = r
        print(f"{name:>22}: ppl {r['perplexity']:6.3f}  kl {r['kl_vs_fp16']:.4f}  top1 {100 * r['top1_agreement']:5.1f}%  "
              f"weights {r['weight_mb']:5.0f} MB  b1 {r['decode_tok_s_b1']:6.1f} tok/s  b32 {r['decode_tok_s_b32']:7.1f} tok/s")
        del model
        torch.cuda.empty_cache()

    save("quant", {"args": vars(args), "device": device_info(), "results": results})


if __name__ == "__main__":
    main()
