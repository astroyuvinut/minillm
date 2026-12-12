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
- prefill is still one sequence at a time. batching prefills is on the list.
- this slot cache still reserves `max_len` per request up front. that waste is exactly what paged attention fixes next.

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

## environment

- windows path length limit broke `pip install torch` inside the project folder (deep site-packages paths > 260 chars). venv lives at `~/.venvs/minillm` instead.
