import torch

from common import save, timed


def main():
    n = 256 * 2**20
    src = torch.empty(n, dtype=torch.float32, device="cuda")
    dst = torch.empty_like(src)
    secs = timed(lambda: dst.copy_(src), warmup=5, iters=30)
    gbps = 2 * src.nbytes / secs / 1e9
    print(f"device-to-device copy: {gbps:.0f} GB/s")
    save("bandwidth", {"copy_gb_per_s": round(gbps, 1), "bytes_moved": 2 * src.nbytes})


if __name__ == "__main__":
    main()
