import torch

from minillm.engine.kv_cache import KVCache
from minillm.engine.sampler import SamplingParams, make_generator, sample


def left_pad(prompts, pad_id, device):
    width = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), width), pad_id, dtype=torch.long, device=device)
    valid = torch.zeros(len(prompts), width, dtype=torch.bool, device=device)
    for i, p in enumerate(prompts):
        ids[i, width - len(p):] = torch.tensor(p, device=device)
        valid[i, width - len(p):] = True
    positions = (valid.long().cumsum(-1) - 1).clamp(min=0)
    return ids, valid, positions


def prefill_mask(valid):
    t = valid.shape[1]
    causal = torch.ones(t, t, dtype=torch.bool, device=valid.device).tril()
    mask = causal[None] & valid[:, None, :]
    mask |= torch.eye(t, dtype=torch.bool, device=valid.device)[None]
    return mask[:, None]


@torch.inference_mode()
def generate_static(model, prompts, params: SamplingParams, eos_ids=(), pad_id=0):
    device = model.embed.weight.device
    ids, valid, positions = left_pad(prompts, pad_id, device)
    b, t = ids.shape
    cache = KVCache(model.cfg, b, t + params.max_tokens, device, model.embed.weight.dtype)
    gen = make_generator(params, device)

    logits = model(ids, positions=positions, cache=cache, mask=prefill_mask(valid), last_only=True)[:, -1]
    pos = positions[:, -1]
    outs = [[] for _ in range(b)]
    done = [False] * b

    for step in range(params.max_tokens):
        nxt = sample(logits, params, gen)
        for i, tok in enumerate(nxt.tolist()):
            if done[i]:
                continue
            outs[i].append(tok)
            if tok in eos_ids or len(outs[i]) >= params.max_tokens:
                done[i] = True
        if all(done):
            break

        finished = torch.tensor(done, device=device)
        nxt = nxt.masked_fill(finished, pad_id)
        valid = torch.cat([valid, torch.ones(b, 1, dtype=torch.bool, device=device)], dim=1)
        pos = pos + 1
        logits = model(nxt[:, None], positions=pos[:, None], cache=cache, mask=valid[:, None, None, :])[:, -1]

    return outs
