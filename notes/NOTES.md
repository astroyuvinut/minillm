# notes

running log of decisions, bugs and things that didn't work.

## model

- went with Qwen2.5-0.5B-Instruct. small enough to iterate on an 8 GB laptop gpu, and it has the interesting bits (GQA, qkv bias, tied embeddings) that a toy gpt-2 doesn't.
- config.json says `torch_dtype: bfloat16` but everything here runs fp16 on gpu and fp32 for the correctness tests.
- my module names are different from HF on purpose (`blocks.N.attn.q` instead of `model.layers.N.self_attn.q_proj`), the loader has an explicit rename table. any key it doesn't recognise is a hard error instead of a silent skip.
- model is built on the `meta` device and weights are assigned straight in with `load_state_dict(assign=True)`, so there's no throwaway random init of 500M params.
- rope `inv_freq` is not a buffer. if it was, `model.half()` would round it to fp16 and positions past a few thousand drift. it's computed in fp32 per device and cached.
- rope uses the "halves" layout (`rotate_half`), not interleaved pairs. that's what HF Qwen2 does and getting this wrong still produces plausible-looking text, which is why the per-layer test matters.
- GQA: 14 query heads share 2 kv heads. using `scaled_dot_product_attention(..., enable_gqa=True)` so k/v never get physically repeated.
- tied lm_head: after `assign=True` the two params are separate objects pointing at the same storage, so the loader re-ties them explicitly. there's a test that checks the data pointers match.

## correctness

- test hooks every decoder block in both models and compares outputs layer by layer. if something is off it tells me the first layer that diverges instead of just "logits wrong".
- fp32: every layer matches HF well under 1e-3, logits match, argmax identical at every position.
- greedy 50-token generation identical to `hf.generate` on all test prompts. had to pass `repetition_penalty=1.0` and `top_k/top_p/temperature=None` because Qwen's generation_config turns on sampling and a 1.05 repetition penalty by default.
- top-p test at exactly p=0.5 flaked: softmax(log([.5,.3,.15,.05])) gives 0.49999997 for the first token so the boundary token sneaks in. moved the test off the exact boundary, the logic was fine.

## kv cache

- contiguous cache per layer `(batch, kv_heads, max_len, head_dim)`. 12 KB per token for this model (2 * 24 layers * 2 kv heads * 64 dim * 2 bytes).
- positions are absolute and come from `cache.length`, so decode step N uses rope position N, not 0.
- prefill into a non-empty cache (chunked prefill) needs an offset causal mask: query i can see keys `[0, start + i]`. `is_causal=True` in sdpa is only right when q and k have the same length.
- tests: decode logits match full-forward logits, chunked prefill matches one-shot prefill, seeded sampling with cache gives exactly the same tokens as the naive loop.

## batching

- static: left-pad, positions = cumsum(valid) - 1 so every row's real tokens start at position 0. padded query rows would have nothing to attend to (all -inf -> NaN), so the mask lets every position see itself.
- continuous: `Sequence` / `Scheduler` / `ModelRunner` / `Engine`. every step = one batched decode for all running sequences, then prefill for newly admitted ones. finished sequences give their slot back immediately so a waiting request can join on the very next step.
- admission is limited by free slots, max batch and a prefill token budget per step so a burst of long prompts can't stall decoding for everyone.
- decode with sequences of different lengths: gather each slot's k/v up to the longest length in the batch, mask out positions past each sequence's own length.
- (superseded) the first engine prefilled one sequence at a time into a slot cache that reserved `max_len` per request. both were replaced, see below.

## performance: launch bound, not bandwidth bound

- first gpu run: kv cache decode at ~50 ms/token (~20 tok/s). the roofline for this card says ~320 tok/s, so something was very wrong.
- measured the card first: 4096^3 fp16 matmul hits 33 TFLOPS, device-to-device copy 323 GB/s. the gpu is fine.
- an empty elementwise kernel costs ~44 us end to end from python on this laptop (windows + pytorch dispatch). one decode step is ~1100 kernels. 1100 * 44 us ≈ 50 ms. that's the whole step. the gpu is idle most of the time.
- profiler also showed sdpa running `_scaled_dot_product_attention_math` with `repeat_interleave` + a separate softmax, because `enable_gqa=True` isn't supported by the fused kernels here (flash isn't built for sm_120 on windows at all, mem-efficient refuses gqa).
- fix 1: fold the 7 query heads that share a kv head into the query-length dim: `(b, 14, t, d) -> (b, 2, 7t, d)`. for decode t=1 so the mask just broadcasts; for prefill the causal mask gets tiled 7 times. now sdpa picks the efficient kernel. attention cpu time per step dropped ~15x.
- fix 2: cuda graph for the batched decode step. needs fully static shapes, so the graph always runs every slot of the cache with a `(slots, 1, 1, max_len)` mask, and inputs (tokens, positions) live in fixed buffers that get `copy_`'d before `replay()`. idle slots write junk at position 0 of their own slot which is fine because prefill overwrites it.
- the kv write inside the graph uses tensor indexing (`k[layer, rows, :, pos] = ...`) instead of python slicing so nothing depends on python ints.
- prefill stays eager because its shape changes every request (same split vllm uses).
- result: single stream 12 -> 154 tok/s, step latency ~5.4 ms vs ~3.1 ms roofline (~57%).
- the remaining gap: python per step (sampling, building inputs, `.tolist()` sync), rmsnorm upcasts, and the graph attends over the whole `max_len` for every slot even when sequences are short.

## fp16 accuracy

- a fixed "max diff < 0.05 vs hf fp16" test started failing after switching attention kernels (0.2 max). that test was wrong, not the model: two fp16 implementations with different kernels round differently.
- better test: compare both fp16 models to the fp32 reference. ours: mean abs logit error 0.0147, hf fp16: 0.0169. same max error. so my fp16 path is at least as accurate as hf's.

## paged kv cache

- block size 16. the pool is one tensor per layer of shape `(num_blocks * 16, kv_heads, head_dim)`, so a "slot" is just `block * 16 + offset` and writes are a single `index_copy_` per layer.
- block 0 is reserved as a null block. padded rows in a graph write there and padded keys read from there, so padding never needs a branch.
- `BlockManager` owns the free list, ref counts and per-sequence block tables. `check()` asserts the invariants (every block is free xor referenced xor evictable, ref counts match the tables) and a 2000-step randomized test hammers allocate/append/free/prefix reuse against it.
- the number of blocks comes from free memory after the model and graphs are loaded (`gpu_memory_fraction`), or an explicit `kv_cache_gb`.
- `reserve_full=True` allocates `prompt + max_tokens` up front, which is what a contiguous cache does. it exists only so the memory benchmark can compare like for like on the same code.
- result at the same 128 MB of kv memory: contiguous reservation fits 19 concurrent requests and wastes 52% of what it reserves, paged fits 64 with 2.5% waste, 1.8x the throughput.

## preemption

- when a running sequence needs a new block and none are free, the newest running sequence is preempted: its blocks are freed and it goes back to the front of the waiting queue. on readmission it recomputes prompt + generated tokens in one prefill (recompute, not swap: pcie on a laptop is slower than recomputing a 0.5B model).
- no new admissions in a step that preempted, otherwise the scheduler thrashes: admit, preempt, admit again.
- a 1% watermark of blocks is kept free at admission so a freshly admitted batch doesn't immediately preempt itself on the next decode step.
- the tests run with a pool that is too small on purpose and check that outputs are still token-for-token identical to single-request generation, with `num_preemptions > 0`.

## prefix caching

- every full prompt block gets a chained hash: `hash(parent_hash, tokens_in_block)`. two prompts share a cached block only if everything before it matches too.
- hashes are registered after the prefill that wrote them (`commit`), never at allocation, so a half-written block can't be hit.
- the last prompt token is never served from cache, the model has to run on at least one token to produce logits. `reusable = (len - 1) // block_size`.
- freed blocks that have a hash go to an LRU of evictable blocks instead of the free list. they're reused only when the free list is empty, and a later prompt with the same prefix revives them.
- 686-token shared system prompt, 64 requests: mean ttft 1401 ms -> 378 ms, 93% of prompt tokens served from cache.

## chunked prefill, and why it needed cuda graphs

- with a 4096-token prefill budget, a step that admits a long prompt stalls every running decode for the whole prefill. p99 inter-token latency under long-prompt load was ~150 ms.
- chunked prefill: a prompt longer than the step budget is computed over several steps. the scheduler keeps in-flight prefills ahead of new admissions, and a sequence is only sampled once its last chunk is done. state is `num_computed` against a `prefill_target` fixed at admission (an earlier version compared against `len(prompt) + len(output)`, which grows by one after sampling, so finished prefills kept getting rescheduled as one-token prefills).
- first measurement: no improvement at all. 256-token chunks made things worse.
- reason: an eager prefill forward costs ~50 ms on this machine no matter how short (launch bound again, same as decode was). chunking just meant paying that 50 ms more often.
- fix: graph-captured prefill. every prefill chunk in a step is packed into one row of C tokens. a query may see a key only if both belong to the same sequence and the key position is <= the query position, so the mask is `(key_seg == q_seg) & (key_pos <= q_pos)` computed inside the graph. keys are gathered per token from each sequence's block table. graphs are bucketed by C (32 ... budget) and key width (powers of two up to 2 * max_len), 29 graphs at the defaults.
- padding queries point at the null slot and attend to key 0 of the first segment, so no row is ever fully masked (no NaNs).
- eager and graph prefill share the same packed layout, so there is one code path to test.
- prefill of 32 tokens: 55 ms -> 5.6 ms. 512 tokens: 53 ms -> 20 ms. ttft at low load 68 ms -> 13 ms.
- i first reported p99 inter-token latency under long prompts going 152 -> 34 ms. that was wrong: the load generator reused the same prompts at every concurrency level, so from the second level on almost every prompt was a prefix-cache hit and prefill nearly disappeared. found it because whichever level ran first always looked "cold", even after a warmup. each level now gets its own prompts.
- honest numbers: with long prompts (~1100 tokens) the slow steps are 512-token chunks attending over 1-2k keys of context, 50-60 ms each. server-side token gaps match what the client sees, so it's the engine, not delivery.
- key-width buckets were powers of two, so a chunk with 2100 keys ran the 4096-key graph and its dense mask scanned twice the keys it needed. buckets are now linear in steps of 512 above 1024 keys: step p99 56 -> 51 ms.
- chunk size is a median-vs-tail trade-off. 512: step p50 8.6 ms, p99 51 ms. 256: p50 23 ms, p99 31 ms, 5% longer total. smaller chunks mean a prefill rides along on almost every step. kept 512.
- the real fix is a varlen paged prefill attention kernel, so a chunk only touches its own sequence's keys instead of a dense mask over the packed key list.

## split-kv paged attention kernel

- the decode profile showed attention at 7.2 ms of a 10.6 ms step at 4096 context, while reading that context's kv is ~0.16 ms of bandwidth.
- two problems. the mem-efficient sdpa kernel parallelises over (batch, heads, query blocks): one decode query with two kv heads is two thread blocks on a 26-SM gpu. and the paged path first gathered k/v into a contiguous copy, so kv was read twice and written once.
- triton kernel: grid `(batch, kv_heads, splits)`. each program loads its 7 query heads (padded to 16 for `tl.dot`), walks its share of the context in 64-token tiles straight out of the paged pool via the block table, and keeps an online softmax. a second small kernel merges the splits with log-sum-exp.
- split count targets ~4 programs per SM and is derived from the static bucket shape, so it's fixed inside a captured graph.
- fp32 inputs use `input_precision="ieee"` so the exact-match tests against the reference still hold. tf32 flipped argmaxes.
- decode step at 4096 context: 10.6 -> 5.3 ms. batch 32 at 512: 8.0 -> 5.8 ms.

## int8 weight-only quantization

- symmetric per-output-channel int8: `scale = max|w_row| / 127`. no zero point, no calibration data.
- first version dequantized to fp16 and called `F.linear`: 3x slower than fp16, because it materialises an fp16 copy of the weight every call, which reads the int8, writes fp16, then reads fp16 again.
- `torch._weight_int8pack_mm` exists but was slower than fp16 at every batch size tried here, and catastrophically slow above batch 16.
- w8a8 with `torch._int_mm` is fast for big matmuls but needs per-token activation quantization (kl vs fp16 went 10x higher) and the quantize/dequantize kernels eat the win at decode batch sizes.
- final: a triton matmul that loads int8 weights, converts to fp16 in registers and applies the scale in the epilogue. weight bytes read halve, nothing extra is materialised. autotuned per (batch bucket, n, k), results cached on disk.
- autotuning runs during the warmup pass before graph capture, never inside it.
- qkv and gate/up are fused into single linears at load time. fewer, bigger matmuls, and it halves the number of int8 kernels.
- the lm_head is tied to the embedding. quantizing only the head adds an int8 copy while the fp16 embedding stays, so weights went up. the embedding now reads from the same int8 table (`q[ids] * scale[ids]`), so both share 68 MB instead of 272 MB.
- quality on ~52k tokens of python stdlib docstrings (offline, reproducible): perplexity 8.397 -> 8.415, kl vs fp16 0.0038, top-1 agreement 97.2%.

## server

- the engine runs on its own thread and never touches asyncio. requests arrive through a thread-safe queue, aborts through another, and the thread sleeps on an event when there's nothing to do.
- first version pushed every token to the event loop with `call_soon_threadsafe`, which is a self-pipe write per token. at 64 streams that's 64 wakeups per step. tokens are now buffered during a step and handed over in one call per step: 1293 -> 1516 tok/s at 64 concurrent, p99 itl 191 -> 106 ms.
- detokenization is incremental with a prefix/read offset, and holds text back while it ends in a partial utf-8 sequence (`\ufffd`), so emoji and cjk never come out as replacement characters mid-stream.
- stop strings: the detokenizer holds back `len(longest stop) - 1` characters, so a stop string split across tokens is never partially emitted. when one matches the request is aborted in the engine and reported as `finish_reason: stop`.
- client disconnects cancel the response generator, whose `finally` aborts the sequence and frees its blocks. there's a test that opens a stream, reads five chunks, closes it and waits for the kv pool to drain.
- 429 when the waiting queue is full instead of letting latency grow without bound.

## benchmarking method

- a single python client process can't parse 2000+ sse events per second; at 32+ streams the measured inter-token latency became bursts of 0.3 ms gaps. the load generator now spreads clients over 4 processes and also reads server-side ttft from `/metrics`.
- `ignore_eos` on all throughput runs so every configuration produces exactly the same number of tokens.
- the cuda profiler can't read gpu counters on this machine without admin rights (cupti_error_insufficient_privileges), so the decode breakdown times each component as its own cuda graph with cuda events.
- eager timings drift with gpu clocks; decode step latency is measured in interleaved rounds and reported as the median.

## environment

- windows path length limit broke `pip install torch` inside the project folder (deep site-packages paths > 260 chars). venv lives at `~/.venvs/minillm` instead.
- triton on windows comes from the `triton-windows` package, pinned to the 3.7 line to match torch 2.11. everything that uses it falls back to plain pytorch if it isn't installed.
- vllm doesn't support windows, so the external baseline is hugging face `generate`, including its static cache + `torch.compile` mode.
