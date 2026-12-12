import torch

from minillm.engine.sampler import sample


class ModelRunner:
    def __init__(self, model, cache):
        self.model = model
        self.cache = cache
        self.device = model.embed.weight.device

    @torch.inference_mode()
    def prefill(self, seq):
        ids = torch.tensor([seq.prompt], device=self.device)
        view = self.cache.prefill_view(seq.slot)
        return self.model(ids, cache=view, last_only=True)[:, -1]

    @torch.inference_mode()
    def decode(self, seqs):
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
