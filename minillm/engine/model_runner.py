import bisect

import numpy as np
import torch

from minillm.engine.block_manager import NULL_BLOCK
from minillm.engine.paged_cache import paged_decode_attention
from minillm.engine.sampler import sample_rows


def batch_buckets(max_batch):
    sizes = [1, 2, 4, 8] + list(range(16, max_batch + 1, 16))
    return sorted({s for s in sizes if s <= max_batch} | {max_batch})


def context_buckets(max_blocks, smallest=16):
    sizes, n = [], smallest
    while n < max_blocks:
        sizes.append(n)
        n *= 2
    return sizes + [max_blocks]


def chunk_buckets(budget, smallest=32):
    sizes, n = [], smallest
    while n < budget:
        sizes.append(n)
        n *= 2
    return sizes + [budget]


def key_buckets(largest, smallest=64, linear_from=1024, step=512):
    sizes, n = [], smallest
    while n < min(largest, linear_from):
        sizes.append(n)
        n *= 2
    while n < largest:
        sizes.append(n)
        n += step
    return sizes + [n]


class ModelRunner:
    def __init__(self, model, cache, blocks, max_batch, max_len, cuda_graphs=False, max_prefill_tokens=512,
                 max_prefill_seqs=16, max_prefill_keys=None, fused_attention=None):
        self.model = model
        self.cache = cache
        self.blocks = blocks
        self.bs = cache.block_size
        self.device = model.device
        self.max_blocks = blocks.blocks_for(max_len)
        self.batch_sizes = batch_buckets(max_batch)
        self.context_sizes = context_buckets(self.max_blocks)
        self.max_prefill_seqs = max_prefill_seqs
        available = paged_decode_attention is not None and self.device.type == "cuda"
        self.fused_attention = available if fused_attention is None else fused_attention and available
        self.chunk_sizes = chunk_buckets(max_prefill_tokens)
        self.key_sizes = key_buckets(max_prefill_keys or 2 * max_len)
        self.graphs = {}
        self.prefill_graphs = {}
        if cuda_graphs:
            self._capture_all()

    def _bucket(self, sizes, n):
        return sizes[bisect.bisect_left(sizes, n)]

    @torch.inference_mode()
    def prefill(self, seqs, chunks=None):
        chunks = chunks or [s.prefill_remaining for s in seqs]
        tokens = sum(chunks)
        keys = sum(s.num_computed + n for s, n in zip(seqs, chunks))
        if (self.prefill_graphs and len(seqs) <= self.max_prefill_seqs
                and tokens <= self.chunk_sizes[-1] and keys <= self.key_sizes[-1]):
            c = self._bucket(self.chunk_sizes, tokens)
            w = self._bucket(self.key_sizes, max(keys, c))
            graph, buf, out = self.prefill_graphs[c, w]
            buf.copy_(self._pack_prefill(seqs, chunks, c, w, self.max_prefill_seqs), non_blocking=True)
            graph.replay()
            return out[:len(seqs)].clone()

        packed = self._pack_prefill(seqs, chunks, tokens, keys, len(seqs)).to(self.device, non_blocking=True)
        return self._prefill_forward(packed, tokens, keys, len(seqs))

    def _pack_prefill(self, seqs, chunks, c, w, k):
        bs = self.bs
        buf = np.zeros(4 * c + 3 * w + k, dtype=np.int64)
        tok, pos, slot, qseg = (buf[i * c:(i + 1) * c] for i in range(4))
        kidx, kpos, kseg = (buf[4 * c + i * w:4 * c + (i + 1) * w] for i in range(3))
        sel = buf[4 * c + 3 * w:]
        kseg[:] = -1
        q = kq = 0
        for j, (s, n) in enumerate(zip(seqs, chunks)):
            start, end = s.num_computed, s.num_computed + n
            table = np.asarray(self.blocks.table(s), dtype=np.int64)
            p = np.arange(end)
            index = table[p // bs] * bs + p % bs
            kidx[kq:kq + end], kpos[kq:kq + end], kseg[kq:kq + end] = index, p, j
            tok[q:q + n] = s.all_tokens[start:end]
            pos[q:q + n], slot[q:q + n], qseg[q:q + n] = p[start:], index[start:], j
            sel[j] = q + n - 1
            q, kq = q + n, kq + end
        return torch.from_numpy(buf)

    def _prefill_forward(self, packed, c, w, k):
        tokens, positions, slots, qseg = (packed[i * c:(i + 1) * c] for i in range(4))
        kidx, kpos, kseg = (packed[4 * c + i * w:4 * c + (i + 1) * w] for i in range(3))
        sel = packed[4 * c + 3 * w:4 * c + 3 * w + k]
        mask = (kseg[None, :] == qseg[:, None]) & (kpos[None, :] <= positions[:, None])
        view = self.cache.gather_view(slots, kidx[None])
        logits = self.model(tokens[None], positions=positions[None], cache=view, mask=mask[None, None],
                            select=sel[None])
        return logits[0]

    def _pack(self, seqs, rows, n_blk):
        bs = self.bs
        packed = np.zeros((rows, 3 + n_blk), dtype=np.int64)
        for i, s in enumerate(seqs):
            table = self.blocks.table(s)
            pos = s.length - 1
            packed[i, 0] = s.last_token
            packed[i, 1] = pos
            packed[i, 2] = table[pos // bs] * bs + pos % bs
            used = min(len(table), n_blk)
            packed[i, 3:3 + used] = table[:used]
        return torch.from_numpy(packed)

    def _decode_forward(self, packed, n_blk):
        tokens = packed[:, 0:1]
        positions = packed[:, 1:2]
        slots = packed[:, 2]
        tables = packed[:, 3:]
        if self.fused_attention:
            view = self.cache.decode_view(slots, tables, positions[:, 0] + 1)
            return self.model(tokens, positions=positions, cache=view)[:, -1]
        width = n_blk * self.bs
        mask = torch.arange(width, device=packed.device)[None, :] <= positions
        view = self.cache.view(slots, tables)
        return self.model(tokens, positions=positions, cache=view, mask=mask[:, None, None, :])[:, -1]

    @torch.inference_mode()
    def decode(self, seqs):
        need = max(self.blocks.blocks_for(s.length) for s in seqs)
        if self.graphs:
            rows = self._bucket(self.batch_sizes, len(seqs))
            n_blk = self._bucket(self.context_sizes, need)
            graph, buf, out = self.graphs[rows, n_blk]
            buf.copy_(self._pack(seqs, rows, n_blk), non_blocking=True)
            graph.replay()
            return out[:len(seqs)]

        packed = self._pack(seqs, len(seqs), need).to(self.device, non_blocking=True)
        return self._decode_forward(packed, need)

    def _capture(self, pool, buf, forward):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.inference_mode():
            forward(buf)
        torch.cuda.current_stream().wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, pool=pool):
            out = forward(buf)
        return graph, buf, out

    def _capture_all(self):
        pool = torch.cuda.graph_pool_handle()
        k = self.max_prefill_seqs
        for c in reversed(self.chunk_sizes):
            for w in reversed([w for w in self.key_sizes if w >= c]):
                buf = torch.zeros(4 * c + 3 * w + k, dtype=torch.long, device=self.device)
                self.prefill_graphs[c, w] = self._capture(
                    pool, buf, lambda b, c=c, w=w: self._prefill_forward(b, c, w, k))
        for rows in reversed(self.batch_sizes):
            for n_blk in reversed(self.context_sizes):
                buf = torch.zeros(rows, 3 + n_blk, dtype=torch.long, device=self.device)
                self.graphs[rows, n_blk] = self._capture(
                    pool, buf, lambda b, n_blk=n_blk: self._decode_forward(b, n_blk))
        torch.cuda.synchronize()

    def sample(self, seqs, logits):
        return sample_rows(logits, [s.params for s in seqs], [s.generator for s in seqs])
