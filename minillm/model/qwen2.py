import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Qwen2Config


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


class Rotary:
    def __init__(self, head_dim, theta):
        self.head_dim = head_dim
        self.theta = theta
        self._inv_freq = {}

    def inv_freq(self, device):
        if device not in self._inv_freq:
            exps = torch.arange(0, self.head_dim, 2, dtype=torch.int64, device=device).float() / self.head_dim
            self._inv_freq[device] = 1.0 / (self.theta ** exps)
        return self._inv_freq[device]

    def __call__(self, positions, dtype):
        freqs = positions[..., None].float() * self.inv_freq(positions.device)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(dtype), emb.sin().to(dtype)


def rotate_half(x):
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rope(q, k, cos, sin):
    cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
    return q * cos + rotate_half(q) * sin, k * cos + rotate_half(k) * sin


class Attention(nn.Module):
    def __init__(self, cfg: Qwen2Config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_heads = cfg.num_attention_heads
        self.n_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        d = cfg.hidden_size
        self.q_size = self.n_heads * self.head_dim
        self.kv_size = self.n_kv_heads * self.head_dim
        self.qkv = nn.Linear(d, self.q_size + 2 * self.kv_size, bias=True)
        self.o = nn.Linear(self.q_size, d, bias=False)

    def forward(self, x, cos, sin, cache=None, mask=None):
        b, t, _ = x.shape
        q, k, v = self.qkv(x).split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.reshape(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q, k = apply_rope(q, k, cos, sin)

        if cache is not None and getattr(cache, "fused", False):
            out = cache.attend(self.layer_idx, q, k, v)
        else:
            if cache is not None:
                k, v = cache.update(self.layer_idx, k, v)
            kv_len = k.shape[2]
            if mask is None and t > 1:
                mask = torch.ones(t, kv_len, dtype=torch.bool, device=x.device).tril(kv_len - t)
            out = grouped_attention(q, k, v, mask)
        return self.o(out.transpose(1, 2).reshape(b, t, -1))


def grouped_attention(q, k, v, mask=None):
    b, h, t, d = q.shape
    kv_heads = k.shape[1]
    group = h // kv_heads
    q = q.reshape(b, kv_heads, group * t, d)
    if mask is not None:
        if mask.dim() == 2:
            mask = mask[None, None]
        mask = mask.repeat(1, 1, group, 1) if t > 1 else mask
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    return out.reshape(b, h, t, d)


class MLP(nn.Module):
    def __init__(self, cfg: Qwen2Config):
        super().__init__()
        self.gate_up = nn.Linear(cfg.hidden_size, 2 * cfg.intermediate_size, bias=False)
        self.down = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x):
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(gate) * up)


class Block(nn.Module):
    def __init__(self, cfg: Qwen2Config, layer_idx):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.attn = Attention(cfg, layer_idx)
        self.mlp_norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, cache=None, mask=None):
        x = x + self.attn(self.attn_norm(x), cos, sin, cache, mask)
        return x + self.mlp(self.mlp_norm(x))


class Qwen2(nn.Module):
    def __init__(self, cfg: Qwen2Config):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        self.rotary = Rotary(cfg.head_dim, cfg.rope_theta)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed.weight

    @property
    def device(self):
        return self.norm.weight.device

    @property
    def dtype(self):
        return self.norm.weight.dtype

    def forward(self, input_ids, positions=None, cache=None, mask=None, last_only=False, select=None):
        b, t = input_ids.shape
        if positions is None:
            start = cache.length if cache is not None else 0
            positions = torch.arange(start, start + t, device=input_ids.device).expand(b, t)

        x = self.embed(input_ids)
        cos, sin = self.rotary(positions, x.dtype)
        for block in self.blocks:
            x = block(x, cos, sin, cache, mask)

        if cache is not None:
            cache.advance(t)
        if select is not None:
            rows = torch.arange(b, device=x.device)
            x = x[rows[:, None], select] if select.dim() == 2 else x[rows, select][:, None]
        elif last_only:
            x = x[:, -1:]
        return self.lm_head(self.norm(x))
