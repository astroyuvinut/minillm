import bisect

import numpy as np
import torch

from minillm.engine.block_manager import NULL_BLOCK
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


class ModelRunner:
    def __init__(self, model, cache, blocks, max_batch, max_len, cuda_graphs=False):
        self.model = model
        self.cache = cache
        self.blocks = blocks
        self.bs = cache.block_size
        self.device = model.embed.weight.device
        self.max_blocks = blocks.blocks_for(max_len)
        self.batch_sizes = batch_buckets(max_batch)
        self.context_sizes = context_buckets(self.max_blocks)
        self.graphs = {}
        if cuda_graphs:
            self._capture_all()

    def _bucket(self, sizes, n):
        return sizes[bisect.bisect_left(sizes, n)]

    @torch.inference_mode()
    def prefill(self, seqs):
        bs, dev = self.bs, self.device
        new = [s.all_tokens[s.num_cached:] for s in seqs]
        t = max(len(x) for x in new)
        n_blk = max(self.blocks.blocks_for(s.length) for s in seqs)
        width = n_blk * bs

        tokens = np.zeros((len(seqs), t), dtype=np.int64)
        positions = np.zeros((len(seqs), t), dtype=np.int64)
        slots = np.zeros((len(seqs), t), dtype=np.int64)
        tables = np.full((len(seqs), n_blk), NULL_BLOCK, dtype=np.int64)
        starts = np.zeros(len(seqs), dtype=np.int64)
        counts = np.zeros(len(seqs), dtype=np.int64)
        for i, (s, ids) in enumerate(zip(seqs, new)):
            n = len(ids)
            table = self.blocks.table(s)[:n_blk]
            pos = np.arange(s.num_cached, s.num_cached + n)
            tokens[i, :n] = ids
            positions[i, :n] = pos
            tables[i, :len(table)] = table
            slots[i, :n] = tables[i, pos // bs] * bs + pos % bs
            starts[i], counts[i] = s.num_cached, n

        tokens, positions, slots, tables, starts, counts = (
            torch.from_numpy(a).to(dev, non_blocking=True) for a in (tokens, positions, slots, tables, starts, counts))

        q = torch.arange(t, device=dev)
        keys = torch.arange(width, device=dev)
        valid_q = q[None, :] < counts[:, None]
        mask = keys[None, None, :] <= (starts[:, None] + q[None, :])[:, :, None]
        mask &= valid_q[:, :, None]
        mask[:, :, 0] |= ~valid_q

        view = self.cache.view(slots.reshape(-1), tables)
        logits = self.model(tokens, positions=positions, cache=view, mask=mask[:, None], select=counts - 1)
        return logits[:, -1]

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

    def _capture_all(self):
        pool = torch.cuda.graph_pool_handle()
        for rows in reversed(self.batch_sizes):
            for n_blk in reversed(self.context_sizes):
                buf = torch.zeros(rows, 3 + n_blk, dtype=torch.long, device=self.device)
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side), torch.inference_mode():
                    self._decode_forward(buf, n_blk)
                torch.cuda.current_stream().wait_stream(side)
                graph = torch.cuda.CUDAGraph()
                with torch.inference_mode(), torch.cuda.graph(graph, pool=pool):
                    out = self._decode_forward(buf, n_blk)
                self.graphs[rows, n_blk] = (graph, buf, out)
        torch.cuda.synchronize()

    def sample(self, seqs, logits):
        return sample_rows(logits, [s.params for s in seqs], [s.generator for s in seqs])
