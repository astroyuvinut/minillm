from dataclasses import dataclass

import torch


@dataclass
class SamplingParams:
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    max_tokens: int = 128
    seed: int | None = None
    ignore_eos: bool = False

    @property
    def greedy(self):
        return self.temperature <= 0 or self.top_k == 1


def filter_logits(logits, top_k=0, top_p=1.0):
    if top_k > 0:
        kth = torch.topk(logits, min(top_k, logits.shape[-1]), dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < kth, float("-inf"))

    if top_p < 1.0:
        sorted_logits, order = torch.sort(logits, dim=-1, descending=True)
        probs = sorted_logits.softmax(-1)
        drop = probs.cumsum(-1) - probs > top_p
        sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
        logits = torch.empty_like(logits).scatter_(-1, order, sorted_logits)

    return logits


def sample(logits, params: SamplingParams, generator=None):
    if params.greedy:
        return logits.argmax(-1)
    logits = filter_logits(logits.float() / params.temperature, params.top_k, params.top_p)
    probs = logits.softmax(-1)
    return torch.multinomial(probs, 1, generator=generator).squeeze(-1)


def sample_rows(logits, params_list, generators):
    picks = torch.empty(logits.shape[0], dtype=torch.long, device=logits.device)
    greedy = [i for i, p in enumerate(params_list) if p.greedy]
    seeded = [i for i, p in enumerate(params_list) if not p.greedy and generators[i] is not None]
    free = [i for i, p in enumerate(params_list) if not p.greedy and generators[i] is None]

    if greedy:
        idx = torch.tensor(greedy, device=logits.device)
        picks[idx] = logits[idx].argmax(-1)

    for i in seeded:
        picks[i] = sample(logits[i:i + 1], params_list[i], generators[i])[0]

    if free:
        idx = torch.tensor(free, device=logits.device)
        rows = logits[idx].float()
        temps = torch.tensor([params_list[i].temperature for i in free], device=logits.device)
        rows = rows / temps[:, None]
        top_k = torch.tensor([params_list[i].top_k for i in free], device=logits.device)
        top_p = torch.tensor([params_list[i].top_p for i in free], device=logits.device)
        rows = filter_rows(rows, top_k, top_p)
        picks[idx] = torch.multinomial(rows.softmax(-1), 1).squeeze(-1)

    return picks.tolist()


def filter_rows(logits, top_k, top_p):
    sorted_logits, order = torch.sort(logits, dim=-1, descending=True)
    rank = torch.arange(logits.shape[-1], device=logits.device)[None, :]
    k = torch.where(top_k > 0, top_k, logits.shape[-1])
    sorted_logits = sorted_logits.masked_fill(rank >= k[:, None], float("-inf"))
    probs = sorted_logits.softmax(-1)
    drop = (probs.cumsum(-1) - probs) > top_p[:, None]
    sorted_logits = sorted_logits.masked_fill(drop, float("-inf"))
    return torch.empty_like(logits).scatter_(-1, order, sorted_logits)


def make_generator(params: SamplingParams, device):
    if params.seed is None:
        return None
    g = torch.Generator(device=device)
    g.manual_seed(params.seed)
    return g
