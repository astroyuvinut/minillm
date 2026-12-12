import argparse
import asyncio
import multiprocessing as mp
import os
import re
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
    start = time.time()
    stamps = []
    stream = await client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": prompt}], max_tokens=max_tokens, temperature=0.7,
        stream=True, stream_options={"include_usage": True}, extra_body={"ignore_eos": True})
    tokens = 0
    async for chunk in stream:
        if chunk.choices and chunk.choices[0].delta.content:
            stamps.append(time.time())
        if chunk.usage:
            tokens = chunk.usage.completion_tokens
    end = time.time()
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    return {"start": start, "end": end, "ttft": stamps[0] - start if stamps else end - start, "e2e": end - start,
            "tokens": tokens, "gaps": gaps}


async def run_share(url, model, prompts, max_tokens, concurrency):
    client = AsyncOpenAI(base_url=url + "/v1", api_key="unused", max_retries=0, timeout=600)
    sem = asyncio.Semaphore(concurrency)

    async def guarded(p, n):
        async with sem:
            return await one(client, model, p, n)

    try:
        return await asyncio.gather(*(guarded(p, n) for p, n in zip(prompts, max_tokens)))
    finally:
        await client.close()


def worker(args):
    url, model, prompts, max_tokens, concurrency, start_at = args
    while time.time() < start_at:
        time.sleep(0.001)
    return asyncio.run(run_share(url, model, prompts, max_tokens, concurrency))


def server_ttft(url):
    with urllib.request.urlopen(url + "/metrics") as r:
        text = r.read().decode()
    total = float(re.search(r"^minillm_time_to_first_token_seconds_sum (\S+)$", text, re.M).group(1))
    count = float(re.search(r"^minillm_time_to_first_token_seconds_count (\S+)$", text, re.M).group(1))
    return total, count


def level(pool, procs, url, model, prompts, concurrency, max_tokens):
    procs = max(1, min(procs, concurrency))
    shares = [(url, model, prompts[i::procs], max_tokens[i::procs], max(1, concurrency // procs), time.time() + 1.0)
              for i in range(procs)]
    before = server_ttft(url)
    results = [r for part in pool.map(worker, shares) for r in part]
    after = server_ttft(url)
    wall = max(r["end"] for r in results) - min(r["start"] for r in results)
    ttft = [r["ttft"] * 1e3 for r in results]
    gaps = [g * 1e3 for r in results for g in r["gaps"]]
    tokens = sum(r["tokens"] for r in results)
    return {
        "concurrency": concurrency,
        "client_procs": procs,
        "requests": len(results),
        "wall_s": wall,
        "output_tok_s": tokens / wall,
        "req_s": len(results) / wall,
        "ttft_ms_p50": pct(ttft, 50),
        "ttft_ms_p99": pct(ttft, 99),
        "server_ttft_ms_mean": 1e3 * (after[0] - before[0]) / max(1, after[1] - before[1]),
        "itl_ms_p50": pct(gaps, 50) if gaps else None,
        "itl_ms_p99": pct(gaps, 99) if gaps else None,
        "e2e_s_mean": statistics.mean(r["e2e"] for r in results),
    }


def background(rng):
    n = rng.randint(300, 1200)
    words = [rng.choice(TOPICS) for _ in range(n // 8)]
    return " ".join(f"Note {i}: {w}." for i, w in enumerate(words))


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
    ap.add_argument("--server-args", default="")
    ap.add_argument("--long-prompts", action="store_true")
    ap.add_argument("--client-procs", type=int, default=4)
    args = ap.parse_args()

    proc, url = None, args.url
    if url is None:
        url = f"http://127.0.0.1:{args.port}"
        cmd = [sys.executable, "-m", "minillm.server.app", "--port", str(args.port), "--max-batch", "64",
               "--kv-cache-gb", "1.5", "--ckpt", str(ROOT / "checkpoints" / "qwen2.5-0.5b-instruct")]
        if args.int8:
            cmd += ["--int8", args.int8]
        cmd += args.server_args.split()
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                env={**os.environ, "PYTHONWARNINGS": "ignore"})
    try:
        wait_ready(url, proc)
        def workload(salt, n):
            rng = random.Random(args.seed * 1000 + salt)
            prompts = [rng.choice(STYLES).format(rng.choice(TOPICS)) for _ in range(n)]
            if args.long_prompts:
                prompts = [p + " Use this background material:\n" + background(rng) for p in prompts]
            return prompts, [rng.randint(32, 256) for _ in range(n)]

        rows = []
        with mp.Pool(args.client_procs) as pool:
            warm, _ = workload(0, 32)
            level(pool, args.client_procs, url, "minillm", warm, 16, [64] * 32)
            for i, c in enumerate(args.concurrency, start=1):
                prompts, max_tokens = workload(i, args.requests)
                r = level(pool, args.client_procs, url, "minillm", prompts, c, max_tokens)
                rows.append(r)
                print(f"c={c:3d}  {r['output_tok_s']:7.1f} tok/s  {r['req_s']:5.2f} req/s  "
                      f"ttft p50 {r['ttft_ms_p50']:6.0f} ms  p99 {r['ttft_ms_p99']:6.0f} ms  "
                      f"(server mean {r['server_ttft_ms_mean']:5.0f} ms)  "
                      f"itl p50 {r['itl_ms_p50']:5.1f} ms  p99 {r['itl_ms_p99']:5.1f} ms")
        save(args.name, {"args": vars(args), "rows": rows})
    finally:
        if proc is not None:
            proc.terminate()
            proc.wait(timeout=30)


if __name__ == "__main__":
    main()
