# minillm

A small LLM inference engine written from scratch in PyTorch. My own implementation of Qwen2.5-0.5B, a KV cache, and a continuous batching scheduler, checked token-for-token against Hugging Face `transformers` and benchmarked on a laptop RTX 5060.

**166 tok/s** for a single request and **1,566 tok/s** with 32 concurrent requests on an 8 GB laptop GPU, with output that is token-for-token identical to Hugging Face.

## What's in here

```
minillm/
  model/
    config.py         config.json -> dataclass
    qwen2.py          RMSNorm, RoPE, GQA attention with qkv bias, SwiGLU, tied lm_head
    loader.py         safetensors -> my module names, meta-device init
  engine/
    sampler.py        greedy, temperature, top-k, top-p, seeded
    kv_cache.py       contiguous per-layer cache
    static_batch.py   left-padded static batching
    sequence.py       per-request state
    slot_cache.py     per-slot kv storage for the engine
    scheduler.py      waiting / running queues, admission under a token budget
    model_runner.py   builds batched decode inputs and masks
    engine.py         step loop
  generate.py         cli + single-request naive and cached generation
tests/                correctness vs HF, kv cache, batching, engine, sampler
bench/                bandwidth, decode latency, batching throughput
notes/NOTES.md        decisions, bugs, things that didn't work
```

## Correctness

Nothing gets optimised until it matches the reference.

- Every one of the 24 decoder layers is hooked and compared with the HF model on the same input. fp32 max diff stays under 1e-3, argmax is identical at every position.
- Greedy generation produces the exact same tokens as `hf.generate` (naive loop and KV-cache path).
- The KV-cache path, chunked prefill, static batching and the continuous batching engine are all tested to produce exactly the same tokens as single-request generation, including seeded sampling.

```
pytest
```

```
37 passed
```

fp16 check: both my fp16 model and HF's fp16 model are compared against HF fp32. Mean absolute logit error is 0.0147 for mine and 0.0169 for HF's, with the same max error, so the fp16 path is at least as accurate as the reference implementation.

## Roofline

Decode reads every weight once per step, so it's bounded by memory bandwidth, not FLOPs.

| | |
|---|---|
| weights (fp16, tied embeddings counted once) | 0.99 GB |
| measured device-to-device bandwidth | 324 GB/s |
| ceiling for single-request decode | ~327 tok/s (3.1 ms/step) |
| achieved (cuda graph, short context) | 166 tok/s end to end, 5.3 ms/step |

About 57% of the hardware limit per step. The rest is python between steps (sampling, building inputs), fp32 upcasts in RMSNorm, and the graph attending over the whole cache length for every slot.

## KV cache

![decode latency](bench/results/decode.png)

| context | naive ms/token | kv cache ms/token | kv cache + cuda graph ms/token |
|---|---|---|---|
| 64 | 50.5 | 41.0 | 5.6 |
| 128 | 49.4 | 40.9 | 5.3 |
| 256 | 49.7 | 41.0 | 5.5 |
| 512 | 49.1 | 41.2 | 6.7 |
| 1024 | 47.8 | 41.6 | 7.2 |
| 2048 | 105.2 | 42.6 | 8.0 |
| 4096 | 305.0 | 40.8 | 11.0 |

| 256 tokens, single request | tok/s | peak mem |
|---|---|---|
| naive (recompute every step) | 19.7 | 1044 MB |
| kv cache | 24.1 | 1037 MB |
| kv cache + cuda graph | **165.8** | 1047 MB |

The interesting part: the KV cache alone barely helps at short contexts. Naive and cached are both ~40-50 ms per token up to 1k tokens, because on this machine each kernel launch costs ~44 us from python and a decode step is ~1100 kernels. The step is **launch bound**, the GPU sits idle. Naive only falls behind past 1k tokens, where recomputing attention finally costs more than the launches (305 ms at 4k vs 41 ms cached).

Two fixes, both in `notes/NOTES.md`:

1. **Grouped-query attention fast path.** SDPA fell back to its slow math kernel because the fused kernels don't support `enable_gqa` on this GPU. Folding the 7 query heads that share each KV head into the query-length dimension (`(b, 14, t, d) -> (b, 2, 7t, d)`) gets the fused kernel back.
2. **CUDA graph for decode.** The whole batched decode step is captured once and replayed, so ~1100 launches become one. Shapes are fixed (every slot, full cache length, mask for valid positions); inputs are copied into static buffers before each replay. Prefill stays eager because its shape changes per request.

KV cache size for this model: 2 x 24 layers x 2 KV heads x 64 dims x 2 bytes = **12 KB per token**, so a 4k context is 48 MB.

## Continuous batching

Every engine step runs one batched decode for all running requests. Finished requests free their slot immediately and a waiting request joins on the next step, instead of the whole batch waiting for its longest member.

**256 requests, output lengths 16-256 tokens** (`python bench/bench_batching.py --requests 256 --min-out 16 --max-out 256 --concurrency 8,16,32,64 --skip-eager`):

![batching](bench/results/batching_256.png)

| max concurrent | static tok/s | static batch occupancy | continuous + cuda graph tok/s | continuous occupancy |
|---|---|---|---|---|
| 8 | 80 | 58% | **734** | 98% |
| 16 | 178 | 55% | **1246** | 95% |
| 32 | 317 | 54% | **1566** | 91% |
| 64 | 703 | 53% | **1418** | 83% |

Batch occupancy = useful tokens / (steps x batch size). Static batching wastes about half its slots waiting for the longest request in each batch; continuous keeps them 83-98% full.

Throughput drops from 32 to 64 concurrent. Prefill still runs one request at a time in eager mode, and an eager forward is ~50 ms no matter how short the prompt (launch bound again). 256 prefills x ~50 ms is ~13 s of a ~25 s run, and at 64 slots new requests arrive faster, so decode steps keep getting interrupted. Batched prefill is the next fix.

Separating the two effects on a smaller run (32 requests, 16-128 output tokens):

| max concurrent | static | continuous (eager) | continuous + cuda graph |
|---|---|---|---|
| 1 | 22 | 20 | 158 |
| 4 | 61 | 72 | 455 |
| 8 | 112 | 131 | 677 |
| 16 | 222 | 199 | 838 |
| 32 | 429 | 320 | 1018 |

In eager mode continuous batching doesn't beat static once all requests fit in one batch: there's nothing to schedule and the engine pays for per-slot KV gathers. The scheduling win needs a queue; the raw speed comes from the graph.

## Run it

Create the venv **outside** the project folder. On Windows, torch's deep `site-packages` paths can go past the 260-character path limit when the project sits in a long folder (OneDrive, Desktop), and `pip install torch` fails partway.

Install the CUDA build of torch **before** `pip install -e .`, otherwise pip pulls the CPU-only build from PyPI and everything silently runs on the CPU at ~5 tok/s.

```
python -m venv %USERPROFILE%\.venvs\minillm
%USERPROFILE%\.venvs\minillm\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev]"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line should print a `+cu128` version and `True`. If it prints `+cpu`, reinstall torch from the CUDA index:

```
pip install --force-reinstall --no-deps torch --index-url https://download.pytorch.org/whl/cu128
```

Then download the weights and run:

```
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir checkpoints/qwen2.5-0.5b-instruct

python -m minillm.generate "explain the kv cache like I'm five"
pytest
python bench/bandwidth.py
python bench/bench_decode.py
python bench/bench_batching.py
```

## Roadmap

- [x] model from scratch, matches HF
- [x] KV cache
- [x] static and continuous batching
- [x] cuda graph decode
- [ ] batched prefill
- [ ] paged KV cache (block manager, block tables, preemption)
- [ ] prefix caching
- [ ] INT8 weight-only quantization
- [ ] OpenAI-compatible streaming API
- [ ] benchmarks vs HF `generate` and vLLM

## Limitations

Single GPU, one model family, PyTorch-level kernels only (no custom CUDA or Triton yet). Prefill runs one sequence at a time. The slot cache reserves the full max length per request up front, which is the waste paged attention removes. Numbers are from one Windows laptop (RTX 5060 Laptop, 8 GB, torch 2.11 + CUDA 12.8) and launch overhead on Linux would be lower.
