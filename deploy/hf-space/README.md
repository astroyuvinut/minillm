---
title: minillm
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
short_description: OpenAI-compatible API for a from-scratch LLM engine
pinned: false
---

# minillm API

CPU deployment of [minillm](https://github.com/astroyuvinut/minillm), an LLM inference engine written from scratch in PyTorch, serving Qwen2.5-0.5B-Instruct.

The live console on the [project website](https://astroyuvinut.github.io/minillm/) streams from this Space.

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/v1/chat/completions` | OpenAI-compatible chat, streaming or not |
| POST | `/v1/completions` | OpenAI-compatible text completion |
| GET | `/v1/models` | Served model |
| GET | `/v1/stats` | Live scheduler and KV cache state |
| GET | `/metrics` | Prometheus metrics |
| GET | `/health` | Liveness |

```bash
curl https://astroyuvinut-minillm.hf.space/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "qwen2.5-0.5b-instruct", "messages": [{"role": "user", "content": "Hello"}], "max_tokens": 64}'
```

## Notes

- Runs on the free CPU tier (2 vCPU) with fp32 weights. The CUDA graphs, Triton kernels and INT8 path need a GPU, so the benchmark figures on the website come from an RTX 5060 Laptop GPU, not from this Space.
- The Space sleeps after a period of inactivity; the first request wakes it, which takes a minute or two.
- The image installs minillm from the `main` branch of the GitHub repository. Rebuild the Space to pick up new commits.
