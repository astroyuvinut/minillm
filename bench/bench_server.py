import argparse
import asyncio
import os
import random
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

from openai import AsyncOpenAI

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from bench_batching import STYLES, TOPICS
from common import save

ROOT = Path(__file__).resolve().parents[1]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


async def one(client, model, prompt, max_tokens):
    start = time.perf_counter()
    stamps = []
    stream = await client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=0.7,
        stream=True, stream_options={"include_usage": True})
    tokens = 0
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            stamps.append(time.perf_counter())
        if chunk.usage:
            tokens = chunk.usage.completion_tokens
    end = time.perf_counter()
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    return {"ttft": stamps[0] - start if stamps else end - start, "e2e": end - start, "tokens": tokens, "gaps": gaps}


async def level(url, model, prompts, concurrency, max_tokens):
    client = AsyncOpenAI(base_url=url + "/v1", api_key="unused", max_retries=0, timeout=600)
    sem = asyncio.Semaphore(concurrency)

    async def guarded(p, n):
        async with sem:
            return await one(client, model, p, n)

    start = time.perf_counter()
    results = await asyncio.gather(*(guarded(p, n) for p, n in zip(prompts, max_tokens)))
    wall = time.perf_counter() - start
    await client.close()
    ttft = [r["ttft"] * 1e3 for r in results]
    gaps = [g * 1e3 for r in results for g in r["gaps"]]
    tokens = sum(r["tokens"] for r in results)
    return {
        "concurrency": concurrency,
        "requests": len(results),
        "wall_s": wall,
        "output_tok_s": tokens / wall,
        "req_s": len(results) / wall,
        "ttft_ms_p50": pct(ttft, 50),
        "ttft_ms_p99": pct(ttft, 99),
        "itl_ms_p50": pct(gaps, 50) if gaps else None,
        "itl_ms_p99": pct(gaps, 99) if gaps else None,
        "e2e_s_mean": statistics.mean(r["e2e"] for r in results),
    }


def wait_ready(url, proc, timeout=300):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError("server exited during startup")
        try:
            with urllib.request.urlopen(url + "/health", timeout=2):
                return
        except OSError:
            time.sleep(1)
    raise TimeoutError("server did not become ready")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=None)
    ap.add_argument("--port", type=int, default=8123)
    ap.add_argument("--int8", default=None)
    ap.add_argument("--requests", type=int, default=128)
    ap.add_argument("--concurrency", type=int, nargs="+", default=[1, 8, 32, 64])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default="server")
    args = ap.parse_args()

    proc, url = None, args.url
    if url is None:
        url = f"http://127.0.0.1:{args.port}"
        cmd = [sys.executable, "-m", "minillm.server.app", "--port", str(args.port), "--max-batch", "64",
               "--kv-cache-gb", "1.5", "--ckpt", str(ROOT / "checkpoints" / "qwen2.5-0.5b-instruct")]
        if args.int8:
            cmd += ["--int8", args.int8]
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                env={**os.environ, "PYTHONWARNINGS": "ignore"})
    try:
        wait_ready(url, proc)
        rng = random.Random(args.seed)
        prompts = [rng.choice(STYLES).format(rng.choice(TOPICS)) for _ in range(args.requests)]
        max_tokens = [rng.randint(32, 256) for _ in range(args.requests)]
        asyncio.run(level(url, "minillm", prompts[:8], 8, [16] * 8))

        rows = []
        for c in args.concurrency:
            r = asyncio.run(level(url, "minillm", prompts, c, max_tokens))
            rows.append(r)
            print(f"c={c:3d}  {r['output_tok_s']:7.1f} tok/s  {r['req_s']:5.2f} req/s  "
                  f"ttft p50 {r['ttft_ms_p50']:6.0f} ms  p99 {r['ttft_ms_p99']:6.0f} ms  "
                  f"itl p50 {r['itl_ms_p50']:5.1f} ms  p99 {r['itl_ms_p99']:5.1f} ms")
        save(args.name, {"args": vars(args), "rows": rows})
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=30)


if __name__ == "__main__":
    main()
