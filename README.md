# minillm

An LLM inference engine written from scratch in PyTorch and Triton. My own implementation of Qwen2.5-0.5B, a paged KV cache with prefix caching and preemption, continuous batching with chunked prefill, CUDA-graph-captured decode and prefill, a split-KV paged attention kernel, INT8 weight-only quantization with a fused matmul, and an OpenAI-compatible streaming server.

Every optimisation is checked token-for-token against a reference implementation, and every number below is produced by a script in `bench/` on one 8 GB laptop GPU (RTX 5060 Laptop, Windows, torch 2.11 + CUDA 12.8).

| | |
|---|---|
| single request, fp16 | **169.4 tok/s**, 1.08x Hugging Face `generate` with static cache + `torch.compile` |
| single request, INT8 | **276.5 tok/s**, weights 942 MB -> 473 MB, perplexity +0.2% |
| offline throughput, 64 concurrent | **6,512 tok/s**, 9.9x static batching on the same model code |
| HTTP, 64 concurrent streams | **2,691 tok/s**, p50 time to first token 107 ms |
| KV memory at a fixed budget | 3.4x more concurrent requests than contiguous allocation, 2.6% waste |
| shared 686-token system prompt | time to first token 1263 ms -> 316 ms with prefix caching |

## Architecture

```
  HTTP (FastAPI, SSE)                         engine thread
 +-----------------------+   requests   +---------------------------------------------+
 | /v1/chat/completions  | -----------> | Scheduler   decode first, chunked prefill,   |
 | /v1/completions       |              |             preemption, admission budgets    |
 | detokenizer, stops    | <----------- | BlockManager block tables, ref counts,       |
 | /metrics  429  abort  |  tokens, one |             prefix hashes, LRU eviction      |
 +-----------------------+  batch/step  | ModelRunner packed inputs, CUDA graphs       |
                                        |             decode: batch x context buckets  |
                                        |             prefill: chunk x key-width       |
                                        +----------------------+----------------------+
                                                               |
                                        Qwen2 in PyTorch + Triton kernels
                                        split-KV paged attention, INT8 matmul
```

```
minillm/
  model/
    config.py           config.json -> dataclass
    qwen2.py            RMSNorm, RoPE, GQA attention with qkv bias, SwiGLU, tied lm_head
    loader.py           safetensors -> my module names, fuses qkv and gate/up, meta-device init
  engine/
    block_manager.py    free list, ref counts, block tables, prefix hashing, LRU eviction
    paged_cache.py      per-layer KV pool, slot-mapped writes, decode and prefill views
    scheduler.py        waiting / prefilling / running, chunking, preemption by recompute
    model_runner.py     packed varlen prefill, decode inputs, CUDA graph capture and replay
    engine.py           step loop, config, stats
    sequence.py         per-request state
    sampler.py          greedy, temperature, top-k, top-p, seeded, vectorised per row
    kv_cache.py         contiguous cache (single-request and static paths)
    static_batch.py     left-padded static batching (baseline)
  kernels/
    paged_attention.py  split-KV decode attention over the paged pool
    int8_matmul.py      W8A16 matmul, dequantises in registers
  quant/
    int8.py             per-channel INT8 linear and embedding, model quantisation
  server/
    app.py              OpenAI-compatible endpoints, SSE streaming, CLI
    async_engine.py     engine thread, request streams, abort handling
    detokenizer.py      incremental detokenisation and stop strings
    metrics.py          Prometheus counters and histograms
  generate.py           CLI + single-request naive and cached generation
web/                    standalone website and live console (React + Vite), deployed to GitHub Pages
deploy/                 CPU Docker image of the API, and demo.ps1 to share a local GPU through a tunnel
tests/                  correctness vs HF, engine invariants, kernels, server (GPU and CPU)
bench/                  every number in this README; run_all.py reproduces them
notes/NOTES.md          decisions, bugs, and the things that didn't work
```

## Correctness

Nothing gets optimised until it matches the reference.

- Every one of the 24 decoder layers is hooked and compared with the Hugging Face model on the same input. fp32 max diff stays under 1e-3, argmax identical at every position. Greedy generation matches `hf.generate` exactly.
- The engine is tested to produce **exactly** the same tokens as single-request generation under batching, queueing, requests joining mid-flight, chunked prefill at budgets down to 5 tokens, prefix cache hits, preemption with a deliberately tiny KV pool, reserve-full allocation, CUDA graphs, and seeded sampling.
- `BlockManager.check()` asserts the allocator invariants after every engine step in the tests, plus a 2000-step randomised test.
- The Triton kernels are compared with reference implementations in fp16 and fp32, including inside a captured CUDA graph.
- The server is tested end to end with the official `openai` client: streaming equals non-streaming, stop strings split across tokens, client disconnects freeing KV blocks, 429 under overload, 400 on oversized prompts.
- A tiny randomly initialised Qwen2 runs the full engine and server tests on CPU, so CI checks the scheduler and memory logic without a GPU or weights.

```
pytest
```

fp16: both my fp16 model and Hugging Face's fp16 model are compared against fp32. Mean absolute logit error is 0.0147 for mine and 0.0169 for theirs, same max error.

## Where the time goes

Decode reads every weight once per step, so single-request decode is bound by memory bandwidth.

| | fp16 | INT8 W8A16 |
|---|---|---|
| weight bytes per step (tied embeddings counted once) | 942 MB | 473 MB |
| measured device-to-device bandwidth | 328 GB/s | 328 GB/s |
| roofline step time | 2.87 ms | 1.44 ms |
| measured decode step (graph replay, 512 context) | 4.50 ms | 2.82 ms |
| fraction of roofline | 64% | 51% |

Per-component GPU time of one decode step, each component timed as its own CUDA graph (`python bench/profile_decode.py`):

| batch 1, 512 context | fp16 ms | achieved GB/s | INT8 ms |
|---|---|---|---|
| decode step | 4.50 | 221 | 2.82 |
| attention blocks (24) | 1.32 | | 0.95 |
| &nbsp;&nbsp;qkv + o projections | 0.89 | 99 | 0.49 |
| mlp blocks (24) | 2.32 | 270 | 1.34 |
| final norm + lm_head | 0.75 | 363 | 0.39 |

The big matrices (MLP, lm_head) run at 80-110% of the copy bandwidth. The small attention projections (896 x 1152, 896 x 896) only reach ~100 GB/s, and the remaining gap is ~10 small elementwise kernels per layer (norms, RoPE, residuals). Fusing those is the next step.

## Decode: launch bound, then CUDA graphs

![decode latency](bench/results/decode.png)

| context | naive ms/token | KV cache ms/token | KV cache + CUDA graph ms/token |
|---|---|---|---|
| 64 | 51.7 | 42.1 | 4.55 |
| 256 | 50.5 | 42.3 | 4.69 |
| 1024 | 48.2 | 42.2 | 5.53 |
| 2048 | 104.0 | 41.9 | 4.90 |
| 4096 | 283.2 | 56.0 | 5.01 |

| 256 tokens, single request | tok/s |
|---|---|
| naive (recompute every step) | 16.6 |
| KV cache | 21.2 |
| KV cache + CUDA graph | **189.5** |

The KV cache alone barely helps at short contexts: each kernel launch costs ~44 us from Python on this machine and a decode step is ~1100 kernels, so the step is **launch bound** and the GPU is mostly idle. Capturing the whole batched decode step in a CUDA graph turns ~1100 launches into one. Graphs are captured per (batch bucket, context bucket); all inputs are packed into one int64 tensor so each step does a single host-to-device copy.

KV cache size for this model: 2 x 24 layers x 2 KV heads x 64 dims x 2 bytes = **12 KB per token**.

## Paged KV cache

KV memory is a pool of 16-token blocks. Each sequence owns a block table; writes go through a slot mapping, reads through the table, so memory is allocated as tokens are produced instead of reserving `prompt + max_tokens` up front.

128 requests, up to 512 output tokens, the same 128 MB of KV memory (`python bench/bench_memory.py`):

| allocation | peak concurrent | mean concurrent | KV reserved but unused | throughput |
|---|---|---|---|---|
| contiguous (reserve prompt + max_tokens) | 19 | 16.9 | 52.0% | 2,938 tok/s |
| paged | **64** | 30.6 | **2.6%** | **4,638 tok/s** |

When the pool runs out mid-decode, the newest running sequence is preempted: its blocks are freed and it is recomputed later from its prompt plus the tokens it had already generated. The paged run above preempted 79 times and its outputs are still token-for-token identical to single-request generation (tested).

## Prefix caching

Full prompt blocks are content-addressed with chained hashes, so two prompts share a cached block only if everything before it matches as well. Freed blocks keep their hash in an LRU and are revived by a later prompt with the same prefix.

64 requests sharing a 686-token system prompt (`python bench/bench_prefix.py`):

| | wall time | mean TTFT | p99 TTFT | prompt tokens served from cache |
|---|---|---|---|---|
| prefix caching off | 2.65 s | 1263 ms | 2448 ms | 0% |
| prefix caching on | **0.82 s** | **316 ms** | **624 ms** | 93% |

## Continuous batching and chunked prefill

Every engine step runs one batched decode for all running requests, then one prefill step for in-flight and newly admitted prompts. Finished requests free their blocks immediately and a waiting request joins on the next step.

128 requests, output lengths 32-256 tokens (`python bench/bench_batching.py --requests 128 --concurrency 8,16,32,64 --skip-eager`):

| max concurrent | static batching tok/s | static occupancy | continuous batching tok/s | continuous occupancy |
|---|---|---|---|---|
| 8 | 95 | 60% | **1,408** | 94% |
| 16 | 186 | 59% | **2,489** | 89% |
| 32 | 362 | 58% | **4,119** | 81% |
| 64 | 660 | 57% | **6,512** | 67% |

Occupancy = useful tokens / (steps x batch size). Static batching wastes ~40% of its slots waiting for the longest request in each batch. At 64 the continuous run is partly the drain at the end of a 128-request run.

Long prompts are split into chunks (512 tokens by default) so a burst of long prompts cannot stall decoding for everyone. That alone did not help at first: an eager prefill forward costs ~50 ms on this machine regardless of size, so chunking just paid it more often. The fix was to capture prefill in CUDA graphs too. All chunks in a step are packed into one row with a segment-aware causal mask (a query sees a key only if both belong to the same sequence and the key is not in the future) and replayed from graphs bucketed by chunk length and key width:

| | eager | CUDA graph |
|---|---|---|
| prefill, 32 tokens | 55.2 ms | **5.6 ms** |
| prefill, 512 tokens (16 x 32 packed) | 56.0 ms | **20.7 ms** |
| time to first token over HTTP, idle server | 68 ms | **14 ms** |

With long prompts (~1,100 tokens) the remaining cost is a chunk attending over its sequence's earlier context through a dense mask. Chunk size then trades median against tail latency (96 long-prompt requests, 32 concurrent, engine step times):

| prefill chunk | step p50 | step p99 | total time |
|---|---|---|---|
| 512 tokens (default) | 8.6 ms | 51 ms | 11.4 s |
| 256 tokens | 23.3 ms | 31 ms | 12.0 s |

Smaller chunks mean a prefill rides along on almost every step. A varlen paged prefill kernel, where each chunk reads only its own sequence's keys, would remove most of the tail; it is the next kernel on the list.

## Paged attention kernel

The decode profile showed attention taking 7.2 ms of a 10.6 ms step at 4096 tokens of context, while reading that context is ~0.16 ms of bandwidth. PyTorch's memory-efficient SDPA kernel parallelises over queries and heads, and a single decode query with two KV heads is two thread blocks on a 26-SM GPU; the paged path also gathered K/V into a contiguous copy first.

`minillm/kernels/paged_attention.py` reads K/V straight out of the paged pool through the block table, shares each KV tile across the 7 query heads of its group, and splits long contexts across thread blocks, merging the partial softmaxes with a log-sum-exp reduction. The split count is derived from the graph bucket so it is static inside a captured graph.

| decode step | SDPA + gather | Triton split-KV |
|---|---|---|
| batch 1, 4096 context | 10.6 ms | **4.9 ms** |
| batch 32, 512 context | 8.0 ms | **5.6 ms** |

## INT8 weight-only quantization

Symmetric per-output-channel INT8 for every linear layer, no calibration data. The W8A16 path is a Triton matmul that loads INT8 weights, converts them to fp16 in registers and applies the scale in the epilogue, so the bytes read per step halve and nothing is materialised. The embedding and the tied lm_head share one INT8 table.

Quality on ~52k tokens of Python standard library docstrings (offline and reproducible), speed through the engine (`python bench/bench_quant.py`):

| | weights | perplexity | KL vs fp16 | top-1 agreement | batch 1 tok/s | batch 32 tok/s |
|---|---|---|---|---|---|---|
| fp16 | 942 MB | 8.397 | - | 100% | 191.5 | 5,412 |
| INT8 W8A16, layers only | 602 MB | 8.410 | 0.0032 | 97.5% | 262.4 | 6,889 |
| **INT8 W8A16** | **473 MB** | **8.415** | **0.0038** | **97.2%** | **304.6** | **7,721** |
| INT8 W8A8 (`torch._int_mm`) | 473 MB | 8.658 | 0.0368 | 91.3% | 154.7 | 4,642 |

W8A8 is kept for comparison: per-token activation quantization costs 10x the KL divergence, and at decode batch sizes the extra quantize/dequantize kernels eat the INT8 matmul speedup.

## Compared with Hugging Face

vLLM does not run on Windows, so the baseline is Hugging Face `transformers` on the same GPU, including its fastest single-request mode, static cache + `torch.compile` (`python bench/bench_hf.py`):

| | single request, 256 tokens | 128 requests, batch 32 |
|---|---|---|
| HF `generate` | 12.8 tok/s | 201 tok/s (static batches) |
| HF `generate`, static cache + `torch.compile` | 156.5 tok/s | - |
| minillm fp16 | **169.4 tok/s** | **3,482 tok/s** |
| minillm INT8 | **276.5 tok/s** | **4,789 tok/s** |

Hugging Face's eager path is launch bound on this machine in the same way my own eager path is; with a static cache and `torch.compile` it captures CUDA graphs too and lands within 8% of the fp16 engine for a single request. The batched gap is continuous batching against static batches that wait for their longest request.

## OpenAI-compatible server

```
python -m minillm.server.app --int8 w8a16
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="unused")
stream = client.chat.completions.create(
    model="qwen2.5-0.5b-instruct",
    messages=[{"role": "user", "content": "Explain paged attention in one paragraph."}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

- `/v1/chat/completions` and `/v1/completions`, streaming (SSE) and non-streaming, `stop`, `seed`, `temperature`, `top_p`, `top_k`, `max_tokens`, `stream_options.include_usage`.
- The engine runs on its own thread; tokens are handed to the event loop in one batch per step.
- Incremental detokenisation never emits half a UTF-8 character and never emits part of a stop string.
- A client disconnect aborts the request and frees its KV blocks. A full admission queue returns 429.
- `/metrics` in Prometheus format: request counts by finish reason, token counters, running/waiting, KV block usage, prefix hit rate, preemptions, TTFT and latency histograms. `/v1/stats` returns the same live state as JSON.
- `--cors-origins` lets a browser app on another origin call the API.

Load test over HTTP: 128 requests per level, 32-256 output tokens, fresh prompts per level, clients spread over 4 processes (`python bench/bench_server.py`):

| concurrent streams | weights | output tok/s | TTFT p50 | TTFT p99 | inter-token p50 | inter-token p99 |
|---|---|---|---|---|---|---|
| 1 | fp16 | 111 | 14 ms | 19 ms | 8.4 ms | 13.4 ms |
| 8 | fp16 | 711 | 32 ms | 49 ms | 8.9 ms | 19.8 ms |
| 32 | fp16 | 1,913 | 46 ms | 162 ms | 12.8 ms | 27.6 ms |
| 64 | fp16 | 2,488 | 118 ms | 249 ms | 19.4 ms | 36.3 ms |
| 1 | INT8 | 157 | 12 ms | 16 ms | 5.9 ms | 10.3 ms |
| 8 | INT8 | 906 | 27 ms | 42 ms | 7.0 ms | 18.2 ms |
| 32 | INT8 | 2,259 | 41 ms | 129 ms | 11.3 ms | 21.9 ms |
| 64 | INT8 | 2,691 | 107 ms | 256 ms | 18.8 ms | 31.9 ms |

Long prompts (~1,100 tokens, 96 requests) at 16 concurrent streams:

| prefill | output tok/s | TTFT p50 | TTFT p99 | inter-token p50 | inter-token p99 |
|---|---|---|---|---|---|
| chunked, 512-token chunks | 689 | 181 ms | 1504 ms | 10.4 ms | 153.3 ms |
| unchunked, 2048-token budget | 605 | 184 ms | 2148 ms | 10.4 ms | 167.5 ms |

Chunking cuts the TTFT tail and adds 14% throughput here. The inter-token tail over HTTP is about 3x the offline step p99 from the table above; token timestamps taken inside the server show the same tail, so it comes from within the server process (bursts of arrivals, and the engine thread sharing the GIL with the event loop) rather than from delivery.

## Website

**https://astroyuvinut.github.io/minillm/**

A standalone site in [`web/`](web) (React, TypeScript, Vite) that tells the story of the engine and includes a live console. Every figure on the page is imported from `bench/results` at build time, so the site cannot drift from the measurements. GitHub Actions builds and deploys it to GitHub Pages.

The console streams from any running minillm server and shows its live state: time to first token, decode speed, KV blocks in use, prefix-cache hits. To use it against your own GPU:

```
python -m minillm.server.app --cors-origins https://astroyuvinut.github.io
```

then open the site (or `https://astroyuvinut.github.io/minillm/?api=http://127.0.0.1:8000`).

To share a live demo from a local GPU, [`deploy/demo.ps1`](deploy/demo.ps1) starts the server with INT8 weights, opens a [Cloudflare quick tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/do-more-with-tunnels/trycloudflare/) (free, no account) and prints a link to the site with the tunnel as its endpoint. It needs `cloudflared` (`winget install --id Cloudflare.cloudflared`); the address changes on every run, and Ctrl+C stops both processes.

```
.\deploy\demo.ps1 -Python <path to the venv's python.exe>
```

To work on the site locally:

```
cd web
npm install
npm run dev
```

The hero is a live simulation of the paged allocator on a canvas: each coloured block is a 16-token KV block owned by one request, requests arrive, grow, finish and get preempted, and you can hover a block to see its owner or click to submit a request. Motion uses [Lenis](https://github.com/darkroomengineering/lenis), [GSAP](https://gsap.com) and components from [React Bits](https://github.com/DavidHDev/react-bits); everything respects `prefers-reduced-motion`, and the simulation pauses off screen. Licenses are listed in [`web/THIRD_PARTY_NOTICES.md`](web/THIRD_PARTY_NOTICES.md).

## Run it

Create the venv **outside** the project folder: on Windows, torch's deep `site-packages` paths can exceed the 260-character path limit inside long folders (OneDrive, Desktop). Install the CUDA build of torch **before** the package, otherwise pip pulls the CPU build.

```
python -m venv %USERPROFILE%\.venvs\minillm
%USERPROFILE%\.venvs\minillm\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -e ".[dev,server,quant]"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last line should print a `+cu128` version and `True`. Then:

```
hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir checkpoints/qwen2.5-0.5b-instruct

python -m minillm.generate "explain the kv cache like I'm five"
python -m minillm.generate "explain the kv cache like I'm five" --int8 w8a16
python -m minillm.server.app
pytest
python bench/run_all.py
```

Triton comes from `triton-windows` on Windows and `triton` on Linux (`.[quant]`). Without it everything still runs, falling back to PyTorch attention and dequantise-then-matmul.

## Roadmap

- [x] model from scratch, matches HF
- [x] KV cache, static and continuous batching
- [x] CUDA graph decode
- [x] paged KV cache, preemption by recompute
- [x] prefix caching
- [x] batched and chunked prefill, CUDA graph prefill
- [x] split-KV paged attention kernel
- [x] INT8 weight-only quantization with a fused kernel
- [x] OpenAI-compatible streaming server with metrics
- [x] benchmarks vs Hugging Face `generate`
- [ ] varlen paged prefill attention kernel (long-prompt tail latency)
- [ ] fuse RMSNorm, RoPE and residual adds (the remaining gap to the roofline)
- [ ] engine in its own process, so the event loop never competes with it for the GIL
- [ ] speculative decoding
- [ ] FP8 / INT8 KV cache
- [ ] tensor parallelism

## Limitations

Single GPU, one model family. Numbers are from one Windows laptop, where kernel launches are unusually expensive (~44 us each); on Linux the eager paths would be considerably faster and the CUDA graph gains smaller. Preemption recomputes rather than swapping to host memory. The prefill path gathers keys per token, which duplicates shared prefixes within a step; a paged prefill kernel would avoid that. Design decisions, dead ends and debugging notes are in [`notes/NOTES.md`](notes/NOTES.md).
