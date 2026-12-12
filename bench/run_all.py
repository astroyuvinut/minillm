import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent

RUNS = [
    ["bandwidth.py"],
    ["bench_decode.py"],
    ["profile_decode.py"],
    ["bench_batching.py", "--requests", "128", "--concurrency", "8,16,32,64", "--skip-eager"],
    ["bench_memory.py"],
    ["bench_prefix.py"],
    ["bench_quant.py"],
    ["bench_hf.py"],
    ["bench_server.py"],
    ["bench_server.py", "--int8", "w8a16", "--name", "server_int8"],
    ["bench_server.py", "--long-prompts", "--requests", "96", "--concurrency", "16", "32",
     "--name", "server_long_chunked"],
    ["bench_server.py", "--long-prompts", "--requests", "96", "--concurrency", "16", "32",
     "--name", "server_long_unchunked", "--server-args", "--no-chunked-prefill --max-prefill-tokens 2048"],
]


def main():
    only = set(sys.argv[1:])
    for args in RUNS:
        if only and args[0] not in only:
            continue
        start = time.time()
        print(f"\n=== {' '.join(args)}", flush=True)
        result = subprocess.run([sys.executable, "-u", *args], cwd=HERE)
        print(f"=== exit {result.returncode} in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
