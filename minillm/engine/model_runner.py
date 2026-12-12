import torch

from minillm.engine.sampler import sample


class ModelRunner:
    def __init__(self, model, cache, cuda_graphs=False):
        self.model = model
        self.cache = cache
        self.device = model.embed.weight.device
        self.graphed = GraphedDecoder(model, cache) if cuda_graphs else None

    @torch.inference_mode()
    def prefill(self, seq):
        ids = torch.tensor([seq.prompt], device=self.device)
        view = self.cache.prefill_view(seq.slot)
        return self.model(ids, cache=view, last_only=True)[:, -1]

    @torch.inference_mode()
    def decode(self, seqs):
        if self.graphed is not None:
            return self.graphed.run(seqs)

        dev = self.device
        lengths = torch.tensor([s.length for s in seqs], device=dev)
        tokens = torch.tensor([[s.last_token] for s in seqs], device=dev)
        slots = torch.tensor([s.slot for s in seqs], device=dev)
        write_pos = lengths - 1
        kv_len = int(lengths.max())

        mask = torch.arange(kv_len, device=dev)[None, :] < lengths[:, None]
        view = self.cache.decode_view(slots, write_pos, kv_len)
        return self.model(tokens, positions=write_pos[:, None], cache=view, mask=mask[:, None, None, :])[:, -1]

    def sample(self, seqs, logits):
        if all(s.params.greedy for s in seqs):
            return logits.argmax(-1).tolist()
        return [sample(logits[i:i + 1], s.params, s.generator).item() for i, s in enumerate(seqs)]


class GraphedDecoder:
    def __init__(self, model, cache, warmup=3):
        self.model = model
        self.cache = cache
        dev = model.embed.weight.device
        n, cap = cache.num_slots, cache.capacity

        self.tokens = torch.zeros(n, 1, dtype=torch.long, device=dev)
        self.positions = torch.zeros(n, 1, dtype=torch.long, device=dev)
        self.mask = torch.zeros(n, 1, 1, cap, dtype=torch.bool, device=dev)
        self.cols = torch.arange(cap, device=dev)
        self.view = cache.full_view(self.positions[:, 0])
        self._fill_mask()

        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side), torch.inference_mode():
            for _ in range(warmup):
                self._forward()
        torch.cuda.current_stream().wait_stream(side)

        self.graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(self.graph):
            self.logits = self._forward()

    def _forward(self):
        return self.model(self.tokens, positions=self.positions, cache=self.view, mask=self.mask)[:, -1]

    def _fill_mask(self):
        torch.le(self.cols[None, :], self.positions, out=self.mask.view(self.mask.shape[0], -1))

    def run(self, seqs):
        n = self.cache.num_slots
        tokens = [0] * n
        positions = [0] * n
        for s in seqs:
            tokens[s.slot] = s.last_token
            positions[s.slot] = s.length - 1
        self.tokens.copy_(torch.tensor(tokens).view(n, 1), non_blocking=True)
        self.positions.copy_(torch.tensor(positions).view(n, 1), non_blocking=True)
        self._fill_mask()
        self.graph.replay()
        return self.logits[[s.slot for s in seqs]]
